# SPDX-License-Identifier: Apache-2.0
"""Select existing expert replicas from a frozen conditional CDF.

The owning static-placement loader validates table values and loads identical
weights/scales into every physical replica. This component changes only the
logical-to-physical mapping hook of an explicitly installed router instance.
"""
from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from types import MethodType

import torch
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import direct_register_custom_op

_OWNER = "_hcu_static_lplb_owner"


def _validate_tables(replica_map, cdf):
    if (not isinstance(replica_map, torch.Tensor)
            or not isinstance(cdf, torch.Tensor)
            or replica_map.ndim != 2 or replica_map.shape != cdf.shape
            or min(replica_map.shape) <= 0
            or replica_map.dtype not in (torch.int32, torch.int64)
            or cdf.dtype != torch.float32
            or replica_map.device != cdf.device
            or not replica_map.is_contiguous() or not cdf.is_contiguous()):
        raise ValueError("Static LPLB requires contiguous [logical, replicas] integer map and FP32 CDF")


@triton.jit
def _remap_kernel(Ids, Replicas, Cdf, Uniforms, Out, N: tl.constexpr,
                  LOGICAL: tl.constexpr, COPIES: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(Ids + offsets, offsets < N, other=-1)
    active = (offsets < N) & (logical >= 0) & (logical < LOGICAL)
    u = tl.load(Uniforms + offsets, offsets < N, other=0.0)
    selected = tl.full((BLOCK,), -1, tl.int64)
    last_valid = tl.full((BLOCK,), -1, tl.int64)
    for column in tl.static_range(COPIES):
        address = logical * COPIES + column
        replica = tl.load(Replicas + address, active, other=-1).to(tl.int64)
        cutoff = tl.load(Cdf + address, active, other=0.0)
        valid = active & (replica >= 0)
        last_valid = tl.where(valid, replica, last_valid)
        selected = tl.where(valid & (selected < 0) & (u < cutoff), replica, selected)
    # A last-valid fallback protects against a rounded terminal CDF. Never
    # return a padding column merely because its repeated CDF equals one.
    selected = tl.where(selected >= 0, selected, last_valid)
    result = tl.where(logical < 0, logical, tl.where(active, selected, -1))
    tl.store(Out + offsets, result, offsets < N)


def _remap_fake(ids: torch.Tensor, replica_map: torch.Tensor,
                cdf: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(ids, memory_format=torch.contiguous_format)


def _remap(ids: torch.Tensor, replica_map: torch.Tensor,
           cdf: torch.Tensor, uniforms: torch.Tensor) -> torch.Tensor:
    output = _remap_fake(ids, replica_map, cdf, uniforms)
    if ids.numel():
        _remap_kernel[(triton.cdiv(ids.numel(), 128),)](
            ids, replica_map, cdf, uniforms, output, ids.numel(),
            replica_map.shape[0], replica_map.shape[1], 128,
        )
    return output


direct_register_custom_op(
    op_name="hcu_static_lplb_remap", op_func=_remap, fake_impl=_remap_fake,
)


def remap_topk_ids(topk_ids: torch.Tensor, replica_map: torch.Tensor,
                   cdf: torch.Tensor, uniforms: torch.Tensor | None = None) -> torch.Tensor:
    """Map native logical IDs while retaining shape, dtype and negative IDs.

    CDF rows are conditional on a logical expert and include all of its valid
    replicas. The artifact owner handles zero mass by supplying a uniform CDF.
    Native router IDs are in range, with negative IDs denoting padding. A
    positive out-of-range ID is made invalid (-1) without reading either table.
    Explicit uniforms in [0, 1) permit comparison with an independent oracle;
    otherwise the framework CUDA generator advances normally under graph replay.
    """
    _validate_tables(replica_map, cdf)
    if (not isinstance(topk_ids, torch.Tensor) or topk_ids.ndim != 2
            or topk_ids.dtype not in (torch.int32, torch.int64)
            or topk_ids.device != replica_map.device or not topk_ids.is_cuda):
        raise ValueError("Static LPLB requires CUDA integer [tokens, topk] IDs on the replica device")
    ids = topk_ids.contiguous()
    if uniforms is None:
        uniforms = torch.rand(ids.shape, dtype=torch.float32, device=ids.device)
    elif (not isinstance(uniforms, torch.Tensor)
          or uniforms.dtype != torch.float32 or uniforms.device != ids.device
          or uniforms.shape not in (ids.shape, (ids.numel(),))):
        raise ValueError("Static LPLB uniforms must be FP32 [tokens, topk] or flat token-slot values")
    return torch.ops.vllm.hcu_static_lplb_remap(
        ids, replica_map, cdf, uniforms.contiguous(),
    )


@dataclass(frozen=True, eq=False)
class WeightedRoutingOwner:
    replica_map: torch.Tensor
    cdf: torch.Tensor
    ep_rank: int
    layer_index: int

    def remap(self, topk_ids, uniforms=None):
        return remap_topk_ids(topk_ids, self.replica_map, self.cdf, uniforms)


def _owned_apply(router, topk_ids):
    return getattr(router, _OWNER).remap(topk_ids)


def install_weighted_routing(router, replica_map, cdf, ep_rank, layer_index):
    """Bind a single owned router after its static EPLB state is published."""
    _validate_tables(replica_map, cdf)
    if (type(ep_rank) is not int or ep_rank < 0
            or type(layer_index) is not int or layer_index < 0):
        raise ValueError("Static LPLB rank and layer must be nonnegative integers")
    if _OWNER in vars(router) or "_apply_eplb_mapping" in vars(router):
        raise ValueError("Static LPLB cannot replace an existing instance mapping owner")
    original = getattr(router, "_apply_eplb_mapping", None)
    if (not callable(original) or getattr(original, "__self__", None) is not router
            or tuple(signature(original).parameters) != ("topk_ids",)):
        raise ValueError("Static LPLB requires the native bound logical-to-physical mapping hook")
    state = getattr(router, "eplb_state", None)
    native_map = getattr(state, "logical_to_physical_map", None)
    if (not isinstance(native_map, torch.Tensor) or native_map.ndim != 2
            or native_map.shape[0] != replica_map.shape[0]
            or native_map.device != replica_map.device):
        raise ValueError("Static LPLB requires a published matching native EPLB layer state")
    owner = WeightedRoutingOwner(replica_map, cdf, ep_rank, layer_index)
    setattr(router, _OWNER, owner)
    router._apply_eplb_mapping = MethodType(_owned_apply, router)
    return owner
