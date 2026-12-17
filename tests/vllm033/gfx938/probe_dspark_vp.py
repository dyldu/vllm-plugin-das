# SPDX-License-Identifier: Apache-2.0
"""Run with torchrun on eight gfx938 devices to exercise both VP4 groups."""
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist


def module(cls):
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    return obj


def models(device):
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead, UnquantizedEmbeddingMethod,
    )

    from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM
    from hcu_vllm_das.models.v41_pcp import HcuV41PcpForCausalLM, HcuV41Fp4LLM

    target = module(HcuV41PcpForCausalLM)
    llm = target.language_model = module(HcuV41Fp4LLM)
    draft = module(HcuDSparkDeepseekV41ForCausalLM)
    head = llm.lm_head = draft.lm_head = module(ParallelLMHead)
    head.tp_size, head.bias = 1, None
    head.quant_method = UnquantizedEmbeddingMethod()
    weight = torch.empty(129280, 5120, device=device, dtype=torch.bfloat16)
    head.weight = torch.nn.Parameter(weight.normal_(std=.013), requires_grad=False)
    for model in (llm, draft):
        proc = model.logits_processor = module(LogitsProcessor)
        proc.scale, proc.soft_cap, proc.logits_as_input = 1., None, False
        proc.vocab_size = proc.org_vocab_size = 129280
        proc.head_dtype = None
    return target, draft


@torch.inference_mode()
def run():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8 and dist.get_rank() == rank
    cpu_group = dist.new_group(list(range(8)), backend="gloo")
    from vllm.distributed import parallel_state
    from hcu_vllm_das.dsv41.vocab_parallel import prepare_projection

    torch.manual_seed(21)
    target, draft = models(device)
    runner = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.bfloat16), get_model=lambda: target,
        get_draft_model=lambda: draft, device=device,
    )
    dp = SimpleNamespace(world_size=8, ranks=list(range(8)), cpu_group=cpu_group)
    with patch.object(parallel_state, "get_dp_group", return_value=dp):
        if rank == 6:
            draft.logits_processor.scale = 1.2
        assert prepare_projection(runner, True) is None
        draft.logits_processor.scale = 1.
        vp = prepare_projection(runner, True)
        assert vp is not None
        hook = target.language_model.logits_processor.register_forward_hook(lambda *_: None)
        assert prepare_projection(runner, True, vp) is None
        hook.remove()
        assert prepare_projection(runner, True, vp).group is vp.group

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    weight = draft.lm_head.weight
    with torch.cuda.stream(stream):
        for rows in (5, 6, 10, 24, 40, 48, 50, 60):
            x = torch.randn(rows, 5120, device=device, dtype=torch.bfloat16)
            vp.project(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = vp.project(x)
            errors = []
            for step in range(4):
                x.normal_().add_(.1 * rank)
                if step == 1:
                    # A live slice sees an in-place reload on the very next replay.
                    weight[32320:32324].add_(.01)
                graph.replay()
                ref = x @ weight.T
                errors.append((ref - output).float().norm() / ref.float().norm())
            worst = torch.stack(errors).max()
            dist.all_reduce(worst, op=dist.ReduceOp.MAX)
            graph.reset()
            if rank == 0:
                print(f"VP4 rows={rows} maximum relative L2={float(worst):.6g}", flush=True)
            assert float(worst) < .0005, (rank, rows, worst)
    torch.cuda.synchronize()
    vp.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    run()
