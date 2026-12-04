# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for importing and explicitly re-solving static LPLB mass."""
from __future__ import annotations

import json

import pytest
import torch

from hcu_vllm_das.static_lplb_artifact import (
    load_static_lplb_artifact,
    recompute_static_lplb_artifact,
)


def _payload(*, ep_size=2):
    result = {
        "physical_to_logical_map": torch.tensor([[0, 1, 0, 2]]),
        "physical_mass": torch.tensor([[2.0, 5.0, 6.0, 1.0]]) / 14,
    }
    if ep_size is not None:
        result["ep_size"] = ep_size
    return result


def _save(tmp_path, payload=None, name="static.pt"):
    path = tmp_path / name
    torch.save(_payload() if payload is None else payload, path)
    return path


def _load(path, **kwargs):
    options = dict(expected_shape=(1, 4), num_logical_experts=3, ep_size=2)
    options.update(kwargs)
    return load_static_lplb_artifact(path, **options)


def _sample(artifact, logical_ids, uniforms):
    """Independent inverse-CDF oracle with explicit padding handling."""
    flat = logical_ids.flatten()
    output = flat.clone()
    for slot, (logical, uniform) in enumerate(zip(flat.tolist(), uniforms.tolist())):
        if logical < 0:
            continue
        for physical, threshold in zip(
            artifact.replica_map[0, logical].tolist(),
            artifact.cdf[0, logical].tolist(),
        ):
            if uniform < threshold:
                assert physical >= 0
                output[slot] = physical
                break
        else:
            raise AssertionError("CDF did not cover a uniform in [0, 1)")
    return output.reshape(logical_ids.shape)


def test_nonuniform_mass_preserves_logical_topk_weights_and_padding(tmp_path):
    artifact = _load(_save(tmp_path))
    assert artifact.replica_map.tolist() == [[[0, 2], [1, -1], [3, -1]]]
    torch.testing.assert_close(
        artifact.cdf, torch.tensor([[[0.25, 1.0], [1.0, 1.0], [1.0, 1.0]]])
    )
    logical = torch.tensor([[0, 1], [2, -1], [0, 2]])
    weights = torch.tensor([[0.7, 0.3], [1.0, 0.0], [0.9, 0.1]])
    original_weights = weights.clone()
    physical = _sample(artifact, logical, torch.tensor([0.1, 0.4, 0.8, 0.9, 0.8, 0.2]))
    assert physical.tolist() == [[0, 1], [3, -1], [2, 3]]
    recovered = artifact.physical_to_logical_map[0, physical.clamp_min(0)]
    recovered[physical < 0] = physical[physical < 0]
    assert torch.equal(recovered, logical)
    assert torch.equal(weights, original_weights)
    # The same logical choices retain total demand, while rank mass balances.
    torch.testing.assert_close(
        artifact.physical_mass.reshape(1, 2, 2).sum(-1),
        torch.tensor([[0.5, 0.5]]),
    )


def test_cdf_boundaries_and_stratified_uniforms_follow_weights(tmp_path):
    artifact = _load(_save(tmp_path))
    physical = _sample(
        artifact,
        torch.zeros((1, 4), dtype=torch.int64),
        torch.tensor([0.0, 0.24999, 0.25, 0.99999]),
    )
    assert physical.tolist() == [[0, 0, 2, 2]]
    # Deterministic points avoid an empirical tolerance or a flaky RNG test.
    uniforms = torch.arange(400, dtype=torch.float32) / 400
    physical = _sample(artifact, torch.zeros((400, 1), dtype=torch.int64), uniforms)
    assert torch.bincount(physical.flatten(), minlength=4).tolist() == [100, 0, 300, 0]


def test_zero_mass_uses_uniform_valid_replicas(tmp_path):
    payload = _payload()
    payload["physical_mass"].zero_()
    artifact = _load(_save(tmp_path, payload))
    assert artifact.cdf.tolist() == [[[0.5, 1.0], [1.0, 1.0], [1.0, 1.0]]]
    assert _sample(
        artifact, torch.tensor([[0, 0, 1, 2]]), torch.tensor([0.49, 0.5, 0.9, 0.99])
    ).tolist() == [[0, 2, 1, 3]]


def test_safe_cpu_load_and_immutable_tensor_properties(tmp_path, monkeypatch):
    path = _save(tmp_path)
    calls = []
    original = torch.load

    def safe_load(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", safe_load)
    artifact = _load(path, model_name="model")
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    assert artifact.physical_to_logical_map.device.type == "cpu"
    artifact.physical_to_logical_map.fill_(2)
    artifact.physical_mass.zero_()
    artifact.replica_map.fill_(-1)
    artifact.cdf.zero_()
    assert artifact.physical_to_logical_map.tolist() == [[0, 1, 0, 2]]
    assert artifact.cdf[0, 0, 0].item() == 0.25
    plan = artifact.to_static_eplb_plan("Owner", "model")
    assert plan.layer_map(0) == (0, 1, 0, 2)
    assert plan.num_redundant_experts == 1
    assert plan.source_sha256 == artifact.source_sha256
    assert artifact.fingerprint() == _load(path, model_name="model").fingerprint()
    with pytest.raises(ValueError, match="model_name mismatch"):
        artifact.to_static_eplb_plan("Owner", "another-model")


def test_inferred_416_experts_matches_explicit_shape_with_one_safe_load(tmp_path, monkeypatch):
    mapping = torch.cat((torch.arange(384), torch.arange(32))).repeat(40, 1)
    mass = torch.arange(1, 417, dtype=torch.float32).repeat(40, 1)
    mass[0, 0] = mass[0, 384] = 0  # Preserve zero-mass logical fallback too.
    path = _save(tmp_path, dict(ep_size=8, model_name="model",
        physical_to_logical_map=mapping, physical_mass=mass))
    calls = []
    original = torch.load

    def safe_load(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(torch, "load", safe_load)
    inferred = _load(path, expected_shape=(40, None), num_logical_experts=384,
                     ep_size=8, model_name="model")
    assert calls == [{"map_location": "cpu", "weights_only": True}]
    explicit = _load(path, expected_shape=(40, 416), num_logical_experts=384,
                     ep_size=8, model_name="model")
    assert len(calls) == 2
    assert inferred.num_layers == 40 and inferred.num_physical_experts == 416
    assert inferred.fingerprint() == explicit.fingerprint()
    assert torch.equal(inferred.physical_to_logical_map, explicit.physical_to_logical_map)
    assert torch.equal(inferred.physical_mass, explicit.physical_mass)
    assert torch.equal(inferred.replica_map, explicit.replica_map)
    assert torch.equal(inferred.cdf, explicit.cdf)
    assert inferred.cdf[0, 0].tolist() == [0.5, 1.0]
    assert inferred.to_static_eplb_plan("Owner", "model").num_redundant_experts == 32


@pytest.mark.parametrize("layers,physical", [(39, 416), (40, 376), (40, 415), (40, 0)])
def test_inferred_shape_rejects_wrong_layers_or_invalid_physical_capacity(tmp_path, layers, physical):
    mapping = (torch.arange(physical) % 384).repeat(layers, 1)
    path = _save(tmp_path, dict(ep_size=8,
        physical_to_logical_map=mapping, physical_mass=torch.ones((layers, physical))))
    with pytest.raises(ValueError):
        _load(path, expected_shape=(40, None), num_logical_experts=384, ep_size=8)


@pytest.mark.parametrize("shape", [(0, None), (-1, None), (True, None),
    (None, None), (40, False), (40, 0), (40, -1), (40, 416, 1)])
def test_expected_shape_only_allows_inference_for_the_physical_dimension(tmp_path, shape):
    with pytest.raises(ValueError, match="expected_shape"):
        _load(_save(tmp_path), expected_shape=shape)


def test_bound_snapshot_ignores_file_replacement_and_hash_includes_mass(tmp_path):
    path = _save(tmp_path)
    snapshot = _load(path)
    fingerprint = snapshot.fingerprint()
    payload = _payload()
    payload["physical_mass"] = torch.tensor([[6.0, 5.0, 2.0, 1.0]]) / 14
    torch.save(payload, path)
    replacement = _load(path)
    assert torch.equal(snapshot.physical_to_logical_map, replacement.physical_to_logical_map)
    assert snapshot.fingerprint() == fingerprint
    assert snapshot.source_sha256 != replacement.source_sha256
    assert snapshot.to_static_eplb_plan("Owner", "model").source_sha256 != (
        replacement.to_static_eplb_plan("Owner", "model").source_sha256
    )
    assert snapshot.cdf[0, 0, 0].item() == 0.25
    assert replacement.cdf[0, 0, 0].item() == 0.75


@pytest.mark.parametrize("expected_shape", [(1, 4), (1, None)])
@pytest.mark.parametrize("field,value,match", [
    ("physical_to_logical_map", [[0, 1, 0, 2]], "integer"),
    ("physical_to_logical_map", torch.tensor([[0.0, 1.0, 0.0, 2.0]]), "integer"),
    ("physical_to_logical_map", torch.tensor([[0, 1, -1, 2]]), "invalid logical"),
    ("physical_to_logical_map", torch.tensor([[0, 1, 0, 3]]), "invalid logical"),
    ("physical_to_logical_map", torch.tensor([[0, 1, 0, 1]]), "misses logical"),
    ("physical_to_logical_map", torch.tensor([0, 1, 0, 2]), "integer"),
    ("physical_mass", [[1.0, 1.0, 1.0, 1.0]], "floating"),
    ("physical_mass", torch.ones((1, 4), dtype=torch.int64), "floating"),
    ("physical_mass", torch.ones((1, 3)), "floating"),
    ("physical_mass", torch.tensor([[1.0, -1.0, 1.0, 1.0]]), "finite and nonnegative"),
    ("physical_mass", torch.tensor([[1.0, -1e-300, 1.0, 1.0]], dtype=torch.float64),
     "finite and nonnegative"),
    ("physical_mass", torch.tensor([[1.0, float("nan"), 1.0, 1.0]]), "finite and nonnegative"),
    ("physical_mass", torch.tensor([[1.0, float("inf"), 1.0, 1.0]]), "finite and nonnegative"),
    ("physical_mass", torch.tensor([[1.0, 1e300, 1.0, 1.0]], dtype=torch.float64), "float32"),
    ("ep_size", True, "positive integer"),
    ("ep_size", 0, "positive integer"),
    ("model_name", "wrong-model", "model_name mismatch"),
])
def test_rejects_invalid_metadata(tmp_path, field, value, match, expected_shape):
    payload = _payload()
    payload[field] = value
    with pytest.raises(ValueError, match=match):
        _load(_save(tmp_path, payload), model_name="model", expected_shape=expected_shape)


@pytest.mark.parametrize("missing", ["physical_to_logical_map", "physical_mass"])
def test_rejects_missing_tensors(tmp_path, missing):
    payload = _payload()
    del payload[missing]
    with pytest.raises(ValueError, match="tensor"):
        _load(_save(tmp_path, payload))


def test_legacy_sglang_topology_must_be_declared_and_consistent(tmp_path):
    path = _save(tmp_path, _payload(ep_size=None), name="lplb_decode_ep16_r32.pt")
    with pytest.raises(ValueError, match="source EP is unknown"):
        _load(path)
    assert _load(path, source_ep_size=2).ep_size == 2
    path.with_suffix(".json").write_text(json.dumps({"ep_size": 2}))
    assert _load(path).source_ep_size == 2
    with pytest.raises(ValueError, match="declarations disagree"):
        _load(path, source_ep_size=4)
    torch.save(_payload(ep_size=4), path)
    with pytest.raises(ValueError, match="declarations disagree"):
        _load(path)


@pytest.mark.parametrize("expected_shape", [(1, 16), (1, None)])
def test_ep16_mass_cannot_silently_be_reused_for_ep8(tmp_path, expected_shape):
    path = _save(tmp_path, {
        "ep_size": 16,
        "physical_to_logical_map": torch.arange(8).repeat(2).reshape(1, 16),
        "physical_mass": torch.ones((1, 16)) / 16,
    })
    with pytest.raises(ValueError, match="EP16.*EP8.*recomputation"):
        _load(path, expected_shape=expected_shape, num_logical_experts=8, ep_size=8)


def test_offline_recompute_changes_rank_partition_without_changing_logical_demand(tmp_path):
    pytest.importorskip("scipy.optimize")
    payload = _payload(ep_size=4)
    # Optimal EP4 allocation: hot logical 0 has two independent ranks.
    payload["physical_mass"] = torch.tensor([[4.0, 5.0, 4.0, 1.0]]) / 14
    source = _save(tmp_path, payload)
    result = recompute_static_lplb_artifact(
        source,
        tmp_path / "ep2.pt",
        target_ep_size=2,
        num_logical_experts=3,
        model_name="model",
    )
    assert result.ep_size == result.source_ep_size == 2
    assert torch.equal(result.physical_to_logical_map, payload["physical_to_logical_map"])
    torch.testing.assert_close(result.physical_mass, _payload()["physical_mass"])
    logical_demand = torch.zeros((1, 3))
    logical_demand.scatter_add_(1, result.physical_to_logical_map, result.physical_mass)
    torch.testing.assert_close(logical_demand, torch.tensor([[8.0, 5.0, 1.0]]) / 14)
    assert result.cdf[0, 0, 0].item() == pytest.approx(0.25)
    saved = torch.load(tmp_path / "ep2.pt", weights_only=True, map_location="cpu")
    assert saved["recomputed_from_ep_size"] == 4
    assert saved["model_name"] == "model"


def test_offline_recompute_zero_history_uses_uniform_logical_demand(tmp_path):
    pytest.importorskip("scipy.optimize")
    payload = _payload(ep_size=4)
    payload["physical_mass"].zero_()
    result = recompute_static_lplb_artifact(
        _save(tmp_path, payload), tmp_path / "ep2.pt",
        target_ep_size=2, num_logical_experts=3,
    )
    demand = torch.zeros((1, 3))
    demand.scatter_add_(1, result.physical_to_logical_map, result.physical_mass)
    torch.testing.assert_close(demand, torch.full((1, 3), 1 / 3))
    torch.testing.assert_close(
        result.physical_mass.reshape(1, 2, 2).sum(-1), torch.tensor([[0.5, 0.5]])
    )
