# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU import and topology conversion of SGLang static LPLB artifacts.

``physical_mass`` is joint token mass per physical expert, not a normalized
conditional probability. Replica CDFs condition it on each logical expert.
No model, accelerator context, distributed group, or runtime solver is used.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .static_eplb import StaticEplbPlan


def _positive_integer(value: object, name: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"Static LPLB {name} must be a positive integer")
    return value


def _read_payload(path: str | Path) -> tuple[Path, bytes, dict, dict]:
    canonical = Path(path).expanduser().resolve(strict=True)
    raw = canonical.read_bytes()
    # A tensor-only load is mandatory: importing a probability file must never
    # execute arbitrary pickle globals.
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("Static LPLB payload must be a dictionary")
    sidecar_path = canonical.with_suffix(".json")
    sidecar = {}
    if sidecar_path.exists():
        try:
            sidecar = json.loads(sidecar_path.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Static LPLB sidecar must contain valid JSON") from exc
        if not isinstance(sidecar, dict):
            raise ValueError("Static LPLB sidecar must be an object")
    return canonical, raw, payload, sidecar


def _source_ep(payload: dict, sidecar: dict, explicit: int | None) -> int:
    declarations = []
    for label, metadata in (("artifact", payload), ("sidecar", sidecar)):
        if "ep_size" in metadata:
            declarations.append(
                (label, _positive_integer(metadata["ep_size"], f"{label} ep_size"))
            )
    if explicit is not None:
        declarations.append(
            ("source_ep_size", _positive_integer(explicit, "source_ep_size"))
        )
    if not declarations:
        raise ValueError(
            "Static LPLB source EP is unknown: supply artifact/sidecar ep_size "
            "or explicit source_ep_size; the filename is not topology metadata"
        )
    if len({value for _, value in declarations}) != 1:
        raise ValueError("Static LPLB source EP declarations disagree")
    return declarations[0][1]


def _model_name(payload: dict, sidecar: dict, expected: str | None) -> str | None:
    names = []
    for metadata in (payload, sidecar):
        if "model_name" in metadata:
            value = metadata["model_name"]
            if not isinstance(value, str) or not value:
                raise ValueError("Static LPLB model_name must be a nonempty string")
            names.append(value)
    if expected is not None:
        if not isinstance(expected, str) or not expected:
            raise ValueError("Static LPLB model_name must be a nonempty string")
        names.append(expected)
    if len(set(names)) > 1:
        raise ValueError("Static LPLB declared model_name mismatch")
    return names[0] if names else None


@dataclass(frozen=True, slots=True)
class StaticLplbArtifact:
    """Validated immutable CPU data; tensor properties return isolated copies."""

    source_path: str
    source_sha256: str
    source_ep_size: int
    ep_size: int
    num_logical_experts: int
    model_name: str | None
    _map_values: tuple[tuple[int, ...], ...]
    _mass_values: tuple[tuple[float, ...], ...]
    _replica_values: tuple[tuple[tuple[int, ...], ...], ...]
    _cdf_values: tuple[tuple[tuple[float, ...], ...], ...]

    @property
    def num_layers(self) -> int:
        return len(self._map_values)

    @property
    def num_physical_experts(self) -> int:
        return len(self._map_values[0])

    @property
    def physical_to_logical_map(self) -> torch.Tensor:
        return torch.tensor(self._map_values, dtype=torch.int64, device="cpu")

    @property
    def physical_mass(self) -> torch.Tensor:
        return torch.tensor(self._mass_values, dtype=torch.float32, device="cpu")

    @property
    def replica_map(self) -> torch.Tensor:
        return torch.tensor(self._replica_values, dtype=torch.int64, device="cpu")

    @property
    def cdf(self) -> torch.Tensor:
        return torch.tensor(self._cdf_values, dtype=torch.float32, device="cpu")

    def fingerprint(self) -> tuple[object, ...]:
        return (
            self.source_sha256,
            self.ep_size,
            (self.num_layers, self.num_physical_experts),
            self.num_logical_experts,
            self.model_name,
        )

    def to_static_eplb_plan(self, model_key: str, model_name: str) -> StaticEplbPlan:
        if self.model_name is not None and self.model_name != model_name:
            raise ValueError("Static LPLB declared model_name mismatch")
        return StaticEplbPlan(
            model_key=model_key,
            model_name=model_name,
            source_path=self.source_path,
            source_sha256=self.source_sha256,
            record_kind="proposal",
            _map_values=self._map_values,
            num_logical_experts=self.num_logical_experts,
            num_physical_experts=self.num_physical_experts,
            num_redundant_experts=(
                self.num_physical_experts - self.num_logical_experts
            ),
        )


def load_static_lplb_artifact(
    path: str | Path,
    *,
    expected_shape: tuple[int, int | None],
    num_logical_experts: int,
    ep_size: int,
    model_name: str | None = None,
    source_ep_size: int | None = None,
) -> StaticLplbArtifact:
    """Load the exact fixed placement and compact per-logical replica CDF.

    ``expected_shape=(layers, None)`` infers the physical expert count from
    the same safely loaded placement. All remaining validation is identical
    to an explicit physical dimension, and no second file read is required.

    Old SGLang PT files omit the solver topology. Their adjacent JSON sidecar
    supplies ``ep_size``; without it the caller must declare source_ep_size.
    A change of EP requires :func:`recompute_static_lplb_artifact` explicitly.
    """
    if (
        not isinstance(expected_shape, tuple)
        or len(expected_shape) != 2
        or type(expected_shape[0]) is not int
        or expected_shape[0] <= 0
        or (expected_shape[1] is not None
            and (type(expected_shape[1]) is not int or expected_shape[1] <= 0))
    ):
        raise ValueError(
            "Static LPLB expected_shape must contain positive layers and "
            "positive physical experts or None"
        )
    logical = _positive_integer(num_logical_experts, "num_logical_experts")
    ep_size = _positive_integer(ep_size, "ep_size")
    physical = expected_shape[1]
    if physical is not None and (physical < logical or physical % ep_size):
        raise ValueError("Static LPLB physical experts must cover experts and divide EP")
    canonical, raw, payload, sidecar = _read_payload(path)
    mapping = payload.get("physical_to_logical_map")
    if physical is None:
        if (
            not isinstance(mapping, torch.Tensor)
            or mapping.ndim != 2
            or mapping.shape[0] != expected_shape[0]
            or mapping.dtype not in (torch.int32, torch.int64)
            or mapping.layout != torch.strided
        ):
            raise ValueError(
                "Static LPLB physical_to_logical_map must be an integer "
                "[layers, physical] tensor of expected shape"
            )
        physical = mapping.shape[1]
        if physical < logical or physical % ep_size:
            raise ValueError(
                "Static LPLB physical experts must cover experts and divide EP"
            )
        expected_shape = (expected_shape[0], physical)
    source_ep = _source_ep(payload, sidecar, source_ep_size)
    if physical % source_ep:
        raise ValueError("Static LPLB physical experts must divide source EP")
    if source_ep != ep_size:
        raise ValueError(
            f"Static LPLB source EP{source_ep} does not match runtime EP{ep_size}; "
            "explicit offline LP recomputation is required"
        )
    declared_model = _model_name(payload, sidecar, model_name)
    mass = payload.get("physical_mass")
    if (
        not isinstance(mapping, torch.Tensor)
        or tuple(mapping.shape) != expected_shape
        or mapping.dtype not in (torch.int32, torch.int64)
        or mapping.layout != torch.strided
    ):
        raise ValueError(
            "Static LPLB physical_to_logical_map must be an integer "
            "[layers, physical] tensor of expected shape"
        )
    if (
        not isinstance(mass, torch.Tensor)
        or tuple(mass.shape) != expected_shape
        or not mass.dtype.is_floating_point
        or mass.layout != torch.strided
    ):
        raise ValueError(
            "Static LPLB physical_mass must be a floating "
            "[layers, physical] tensor of expected shape"
        )
    mapping = mapping.to(dtype=torch.int64, device="cpu").contiguous()
    source_mass = mass.to(dtype=torch.float64, device="cpu")
    if not bool(torch.isfinite(source_mass).all() and (source_mass >= 0).all()):
        raise ValueError("Static LPLB mass must be finite and nonnegative")
    mass = source_mass.to(dtype=torch.float32).contiguous()
    if bool(((mapping < 0) | (mapping >= logical)).any()):
        raise ValueError("Static LPLB physical layout contains an invalid logical expert ID")
    if not bool(torch.isfinite(mass).all() and (mass >= 0).all()):
        raise ValueError("Static LPLB mass must be finite and nonnegative in float32")
    maps = tuple(tuple(row) for row in mapping.tolist())
    masses = tuple(tuple(row) for row in mass.tolist())
    copies = []
    width = 0
    for layer in maps:
        rows = [[] for _ in range(logical)]
        for physical, expert in enumerate(layer):
            rows[expert].append(physical)
        if any(not row for row in rows):
            raise ValueError("Static LPLB physical layout misses logical experts")
        width = max(width, max(map(len, rows)))
        copies.append(rows)
    replica_layers, cdf_layers = [], []
    for layer_id, layer in enumerate(copies):
        replica_rows, cdf_rows = [], []
        for row in layer:
            weights = [masses[layer_id][physical] for physical in row]
            total = math.fsum(weights)
            if total == 0:
                weights, total = [1.0] * len(row), float(len(row))
            cumulative = 0.0
            cdf = []
            for weight in weights:
                cumulative += weight / total
                cdf.append(min(cumulative, 1.0))
            # Make the final valid slot exact. Padded entries stay at 1 so
            # searchsorted(..., right=True) never chooses them for u in [0,1).
            cdf[-1] = 1.0
            replica_rows.append(tuple(row + [-1] * (width - len(row))))
            cdf_rows.append(tuple(cdf + [1.0] * (width - len(row))))
        replica_layers.append(tuple(replica_rows))
        cdf_layers.append(tuple(cdf_rows))
    return StaticLplbArtifact(
        source_path=str(canonical),
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_ep_size=source_ep,
        ep_size=ep_size,
        num_logical_experts=logical,
        model_name=declared_model,
        _map_values=maps,
        _mass_values=masses,
        _replica_values=tuple(replica_layers),
        _cdf_values=tuple(cdf_layers),
    )


def recompute_static_lplb_artifact(
    path: str | Path,
    output_path: str | Path,
    *,
    target_ep_size: int,
    num_logical_experts: int,
    source_ep_size: int | None = None,
    model_name: str | None = None,
) -> StaticLplbArtifact:
    """Explicit CPU LP re-solve for a new EP, retaining placement and demand.

    Demand is recovered by summing old masses for each logical expert. This
    preserves the source statistics; it does not recalibrate workload drift.
    SciPy is an optional dependency used only by this offline operation.
    """
    canonical, _, payload, sidecar = _read_payload(path)
    source_ep = _source_ep(payload, sidecar, source_ep_size)
    mapping = payload.get("physical_to_logical_map")
    if not isinstance(mapping, torch.Tensor) or mapping.ndim != 2:
        raise ValueError("Static LPLB physical_to_logical_map must be a 2-D tensor")
    artifact = load_static_lplb_artifact(
        canonical,
        expected_shape=tuple(mapping.shape),
        num_logical_experts=num_logical_experts,
        ep_size=source_ep,
        model_name=model_name,
        source_ep_size=source_ep_size,
    )
    target_ep_size = _positive_integer(target_ep_size, "target_ep_size")
    physical = artifact.num_physical_experts
    if physical % target_ep_size:
        raise ValueError("Static LPLB physical experts must divide target EP")
    output = Path(output_path).expanduser().resolve()
    if output == canonical or output.exists():
        raise FileExistsError("Static LPLB recomputation requires a new output path")
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError as exc:
        raise RuntimeError("Offline Static LPLB recomputation requires NumPy and SciPy") from exc

    local = physical // target_ep_size
    physical_ids = np.arange(physical)
    upper = np.zeros((target_ep_size, physical + 1), dtype=np.float64)
    upper[physical_ids // local, physical_ids] = 1.0
    upper[:, -1] = -1.0
    objective = np.zeros(physical + 1)
    objective[-1] = 1.0
    solved = []
    for layer_id, owners in enumerate(artifact._map_values):
        equality = np.zeros((num_logical_experts, physical + 1), dtype=np.float64)
        equality[np.asarray(owners), physical_ids] = 1.0
        demand = equality[:, :-1] @ np.asarray(artifact._mass_values[layer_id])
        total = demand.sum()
        demand = demand / total if total else np.ones(num_logical_experts) / num_logical_experts
        solution = linprog(
            objective,
            A_ub=upper,
            b_ub=np.zeros(target_ep_size),
            A_eq=equality,
            b_eq=demand,
            bounds=(0, None),
            method="highs",
        )
        if not solution.success:
            raise RuntimeError(f"Static LPLB LP failed for layer {layer_id}: {solution.message}")
        mass = solution.x[:-1]
        residual = np.max(np.abs(equality[:, :-1] @ mass - demand))
        if not np.isfinite(mass).all() or np.any(mass < 0) or residual > 1e-7:
            raise RuntimeError(f"Static LPLB LP returned invalid mass at layer {layer_id}")
        solved.append(torch.from_numpy(mass).to(torch.float32))
    result = {
        "format": "static_lplb_physical_mass",
        "version": 1,
        "ep_size": target_ep_size,
        "physical_to_logical_map": artifact.physical_to_logical_map,
        "physical_mass": torch.stack(solved),
        "recomputed_from_sha256": artifact.source_sha256,
        "recomputed_from_ep_size": source_ep,
    }
    if artifact.model_name is not None:
        result["model_name"] = artifact.model_name
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, output)
    return load_static_lplb_artifact(
        output,
        expected_shape=(artifact.num_layers, physical),
        num_logical_experts=num_logical_experts,
        ep_size=target_ep_size,
        model_name=artifact.model_name,
    )
