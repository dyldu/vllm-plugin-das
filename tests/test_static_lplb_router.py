"""CPU ownership checks and explicitly enabled GPU CDF/graph qualification."""
import os
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das import static_lplb_router as routing


def tables(device="cpu", map_dtype=torch.int64):
    # Zero-mass expert 2 has already received a uniform artifact CDF.
    replicas = torch.tensor([[0, 4, -1], [1, 5, 7], [2, 6, -1], [3, -1, -1]],
                            dtype=map_dtype, device=device)
    cdf = torch.tensor([[0.25, 1., 1.], [0., 0.5, 1.], [0.5, 1., 1.], [1., 1., 1.]],
                       dtype=torch.float32, device=device)
    return replicas, cdf


class Router:
    def __init__(self, replicas):
        self.eplb_state = SimpleNamespace(logical_to_physical_map=replicas)

    def _apply_eplb_mapping(self, topk_ids):
        return topk_ids

    def select(self, weights, logical_ids):
        return weights, self._apply_eplb_mapping(logical_ids)


def test_only_owned_instance_changes_and_weights_and_logical_ids_survive(monkeypatch):
    replicas, cdf = tables()
    owned, untouched = Router(replicas), Router(replicas)
    logical = torch.tensor([[0, 1], [-1, 2]], dtype=torch.int64)
    before = logical.clone()
    weights = torch.tensor([[.3, .7], [0., 1.]])
    physical = torch.tensor([[4, 7], [-1, 6]], dtype=torch.int64)
    seen = []

    def kernel(ids, replica_map, row_cdf, uniforms=None):
        seen.append((ids, replica_map, row_cdf, uniforms))
        return physical

    monkeypatch.setattr(routing, "remap_topk_ids", kernel)
    owner = routing.install_weighted_routing(owned, replicas, cdf, ep_rank=3, layer_index=12)
    result_weights, result_ids = owned.select(weights, logical)
    assert result_weights is weights and result_ids is physical
    assert torch.equal(logical, before)
    assert untouched._apply_eplb_mapping(logical) is logical
    assert Router._apply_eplb_mapping(untouched, logical) is logical
    assert owner.replica_map is replicas and owner.cdf is cdf
    assert (owner.ep_rank, owner.layer_index) == (3, 12)
    assert len(seen) == 1 and seen[0][0] is logical
    assert seen[0][1] is replicas and seen[0][2] is cdf


def test_duplicate_or_foreign_instance_owner_is_rejected():
    replicas, cdf = tables()
    router = Router(replicas)
    routing.install_weighted_routing(router, replicas, cdf, 0, 0)
    with pytest.raises(ValueError, match="existing instance"):
        routing.install_weighted_routing(router, replicas, cdf, 0, 0)
    router = Router(replicas)
    router._apply_eplb_mapping = lambda topk_ids: topk_ids
    with pytest.raises(ValueError, match="existing instance"):
        routing.install_weighted_routing(router, replicas, cdf, 0, 0)


@pytest.mark.parametrize("bad", ["dtype", "shape", "strided", "rank", "layer", "state"])
def test_bad_install_contract_is_rejected_before_mutating_router(bad):
    replicas, cdf = tables()
    router = Router(replicas)
    rank = layer = 0
    if bad == "dtype":
        cdf = cdf.double()
    elif bad == "shape":
        cdf = cdf[:, :2]
    elif bad == "strided":
        replicas, cdf = replicas.t(), cdf.t()
    elif bad == "rank":
        rank = -1
    elif bad == "layer":
        layer = True
    else:
        router.eplb_state = None
    with pytest.raises(ValueError):
        routing.install_weighted_routing(router, replicas, cdf, rank, layer)
    assert "_apply_eplb_mapping" not in vars(router)
    assert not hasattr(router, "_hcu_static_lplb_owner")


def test_fake_preserves_shape_dtype_without_touching_cuda():
    replicas, cdf = tables()
    ids = torch.empty((0, 6), dtype=torch.int32)
    out = routing._remap_fake(ids, replicas, cdf, torch.empty_like(ids, dtype=torch.float32))
    assert out.shape == ids.shape and out.dtype == ids.dtype and out.device == ids.device
    with pytest.raises(ValueError, match="CUDA integer"):
        routing.remap_topk_ids(ids, replicas, cdf)


def reference(ids, replicas, cdf, uniforms):
    # Independent CPU inverse-CDF oracle uses searchsorted over valid replicas.
    ids, replicas, cdf, uniforms = (value.cpu() for value in (ids, replicas, cdf, uniforms))
    out = ids.clone()
    for index in range(ids.numel()):
        logical = int(ids.view(-1)[index])
        if logical < 0:
            continue
        if logical >= replicas.shape[0]:
            out.view(-1)[index] = -1
            continue
        valid = replicas[logical] >= 0
        choices = replicas[logical][valid]
        cutoffs = cdf[logical][valid]
        slot = int(torch.searchsorted(cutoffs, uniforms.view(-1)[index], right=True))
        out.view(-1)[index] = choices[min(slot, choices.numel() - 1)]
    return out


gpu = pytest.mark.skipif(os.environ.get("HCU_STATIC_LPLB_GPU_TESTS") != "1",
                         reason="GPU qualification requires an explicitly assigned idle device")


@gpu
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("map_dtype", [torch.int32, torch.int64])
def test_gpu_fixed_uniforms_match_independent_cdf_oracle(id_dtype, map_dtype):
    replicas, cdf = tables("cuda", map_dtype)
    ids = torch.tensor([[0, 1, 2, 3], [0, 1, 2, -1], [-1, 1, 0, 2], [4, 999, 2, -7]],
                       dtype=id_dtype, device="cuda")
    uniforms = torch.tensor([[0., 0., .5, .99], [.25, .5, 0., .9], [.2, .9999999, .9999999, .9],
                             [.3, .4, .5, .6]],
                            dtype=torch.float32, device="cuda")
    actual = routing.remap_topk_ids(ids, replicas, cdf, uniforms)
    assert torch.equal(actual.cpu(), reference(ids, replicas, cdf, uniforms))
    assert torch.equal(ids.cpu()[ids.cpu() < 0], actual.cpu()[ids.cpu() < 0])


@gpu
def test_gpu_ep8_r32_compact_table_covers_all_shapes_and_empty_input():
    replicas = torch.full((384, 33), -1, dtype=torch.int64)
    replicas[:, 0] = torch.arange(384)
    replicas[0, 1:] = torch.arange(384, 416)
    cdf = torch.ones((384, 33), dtype=torch.float32)
    cdf[0] = torch.arange(1, 34, dtype=torch.float32) / 33
    replicas, cdf = replicas.cuda(), cdf.cuda()
    for rows in (0, 1, 7, 32, 64, 257):
        ids = torch.randint(0, 384, (rows, 6), dtype=torch.int64, device="cuda")
        if rows:
            ids[:, 0] = 0  # The logical expert with all 33 physical replicas.
            ids[-1, -1] = -1
        uniforms = torch.rand(ids.shape, dtype=torch.float32, device="cuda")
        actual = routing.remap_topk_ids(ids, replicas, cdf, uniforms.flatten())
        assert torch.equal(actual.cpu(), reference(ids, replicas, cdf, uniforms))


@gpu
def test_gpu_graph_reads_changed_ids_and_uniforms_and_rng_advances():
    replicas, cdf = tables("cuda")
    ids = torch.tensor([[0, 1, 2, -1]], dtype=torch.int64, device="cuda")
    uniforms = torch.zeros(ids.shape, dtype=torch.float32, device="cuda")
    for _ in range(2):
        routing.remap_topk_ids(ids, replicas, cdf, uniforms)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = routing.remap_topk_ids(ids, replicas, cdf, uniforms)
    for value in (.25, .5, .9999999):
        uniforms.fill_(value)
        ids.copy_(torch.tensor([[2, 0, 1, -1]], dtype=ids.dtype, device=ids.device))
        graph.replay()
        assert torch.equal(result.cpu(), reference(ids, replicas, cdf, uniforms))

    # Repeating a large sample makes RNG advancement observable without
    # relying on any single categorical draw changing its selected replica.
    ids = torch.zeros((512, 6), dtype=torch.int32, device="cuda")
    for _ in range(2):
        routing.remap_topk_ids(ids, replicas, cdf)
    torch.cuda.synchronize()
    random_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(random_graph):
        sampled = routing.remap_topk_ids(ids, replicas, cdf)
    snapshots = []
    for _ in range(3):
        random_graph.replay()
        snapshots.append(sampled.cpu().clone())
        assert bool(((sampled == 0) | (sampled == 4)).all())
    assert not torch.equal(snapshots[0], snapshots[1])
    assert not torch.equal(snapshots[1], snapshots[2])
