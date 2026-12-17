# SPDX-License-Identifier: Apache-2.0
"""Project DP-local hidden rows on four disjoint slices of a shared BF16 head."""
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.distributed as dist
from vllm.logger import init_logger

from .verify_head import plain_head

logger = init_logger(f"vllm.{__name__}")
draft_projection = ContextVar("hcu_dspark_draft_projection", default=None)
_WIDTH = 4


@dataclass
class VocabParallel:
    draft: object
    group: object
    shard: torch.Tensor

    @staticmethod
    def supports(rows):
        # On gfx938 the communication cost catches up with the GEMM
        # saving around 72-96 rows. Keep the larger shapes on the local head.
        return 0 < rows <= 60

    def project(self, x):
        # All participants enter from the same padded FULL descriptor. There
        # is deliberately no rank-local fallback once a collective can run.
        rows, hidden = x.shape
        inputs = x.new_empty((_WIDTH * rows, hidden))
        gather = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
        gather(inputs, x.contiguous(), group=self.group)
        local = torch.mm(inputs, self.shard.t())
        recv = torch.empty_like(local)
        dist.all_to_all_single(recv, local, group=self.group)
        return recv.view(_WIDTH, rows, -1).transpose(0, 1).reshape(rows, -1)

    def close(self):
        if self.group is not None and dist.is_initialized():
            dist.destroy_process_group(self.group)
        self.group = None


def prepare_projection(runner, enabled, previous=None):
    """Agree on both graphs before capture. Revalidate the head after profiling."""
    from vllm.distributed.parallel_state import get_dp_group

    dp = get_dp_group()
    if dp.world_size != 8 or dist.get_world_size() != 8:
        return None
    target = runner.get_model()
    draft = runner.get_draft_model()
    local = (enabled and dp.ranks == list(range(8))
             and runner.model_config.dtype == torch.bfloat16
             and plain_head(target, draft, runner.device))
    flag = torch.tensor([int(local)], device="cpu", dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=dp.cpu_group)
    if not flag.item():
        logger.info("DSpark retaining native projections (local admission=%s)", local)
        return None

    # Every rank must construct both groups in the same order. The original
    # Parameter stays live for eager fallback and in-place weight reloads.
    group = previous.group if previous is not None else None
    if group is None:
        for start in range(0, 8, _WIDTH):
            ranks = list(range(start, start + _WIDTH))
            sub = dist.new_group(ranks, backend="nccl")
            if dist.get_rank() in ranks:
                group = sub
    shard = draft.lm_head.weight.chunk(_WIDTH)[dist.get_rank(group)]
    return VocabParallel(draft, group, shard)
