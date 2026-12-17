# SPDX-License-Identifier: Apache-2.0
"""Host-side DSpark graph admission, ownership, and vocabulary row order."""
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor, CudaGraphManager, ModelCudaGraphManager,
)
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from hcu_vllm_das.dsv41 import decode_graph, decode_runner, vocab_parallel
from hcu_vllm_das.dsv41.verify_tail import VerifyTail

FULL = BatchExecutionDescriptor(CUDAGraphMode.FULL, 24, 4, 6)


def config():
    return NS(
        use_v2_model_runner=True, lora_config=None,
        model_config=NS(hf_config=NS(model_type="deepseek_v41"),
                        quantization="hcu_dsv41_ct_w4a8"),
        speculative_config=NS(method="dspark", num_speculative_tokens=5,
                              draft_sample_method="probabilistic"),
        parallel_config=NS(
            data_parallel_size=8, data_parallel_size_local=8, tensor_parallel_size=1,
            pipeline_parallel_size=1, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=True,
            all2all_backend="deepep_low_latency",
        ),
    )


@pytest.mark.parametrize("owner,field,value", [
    ("model_config", "quantization", "hcu_dsv41_channel_fp8"),
    ("model_config", "enforce_eager", True),
    ("model_config", "enable_sleep_mode", True),
    ("parallel_config", "data_parallel_size", 4),
    ("parallel_config", "data_parallel_size_local", 4),
    ("parallel_config", "tensor_parallel_size", 2),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("parallel_config", "pipeline_parallel_size", 2),
    ("parallel_config", "prefill_context_parallel_size", 8),
    ("parallel_config", "enable_expert_parallel", False),
    ("parallel_config", "all2all_backend", "allgather_reducescatter"),
    ("parallel_config", "enable_elastic_ep", True),
    ("parallel_config", "use_ubatching", True),
    ("parallel_config", "enable_dbo", True),
    ("speculative_config", "num_speculative_tokens", 3),
    ("speculative_config", "num_speculative_tokens_per_batch_size", {4: 3}),
    ("speculative_config", "draft_sample_method", "greedy"),
    ("speculative_config", "enable_adaptive_verification", True),
    ("speculative_config", "method", "dflash"),
    (None, "lora_config", object()),
    (None, "use_v2_model_runner", False),
])
def test_runner_scope(owner, field, value):
    cfg = config()
    assert decode_graph.matches(cfg)
    setattr(getattr(cfg, owner) if owner else cfg, field, value)
    assert not decode_graph.matches(cfg)


def test_target_config_cannot_override_actual_parallelism():
    cfg = config()
    cfg.speculative_config.target_parallel_config = config().parallel_config
    cfg.parallel_config.tensor_parallel_size = 2
    assert not decode_graph.matches(cfg)


@pytest.mark.parametrize("changes", [
    {"cg_mode": CUDAGraphMode.PIECEWISE}, {"cg_mode": CUDAGraphMode.NONE},
    {"uniform_token_count": None}, {"num_reqs": None}, {"num_reqs": 3},
    {"num_tokens": 258, "num_reqs": 43}, {"num_ubatches": 2},
])
def test_only_uniform_verify_graphs(changes):
    assert decode_runner._verify_graph(FULL)
    assert not decode_runner._verify_graph(replace(FULL, **changes))


def test_private_factory_captures_warmup_and_forward(monkeypatch):
    assert (GPUModelRunner.initialize_kv_cache.__globals__["ModelCudaGraphManager"]
            is ModelCudaGraphManager)
    assert (decode_runner.DecodeRunner.initialize_kv_cache.__globals__["ModelCudaGraphManager"]
            is decode_runner.VerifyManager)
    manager = decode_runner.VerifyManager.__new__(decode_runner.VerifyManager)
    manager.hidden_states = torch.arange(48)
    trace = []

    manager.tail = NS(record=lambda desc, hidden, warm: trace.append(("tail", len(hidden), warm)))

    def capture(self, create, label):
        for warm in (True, False):
            create(FULL, warm)(CUDAGraphMode.NONE if warm else CUDAGraphMode.FULL)
        create(replace(FULL, uniform_token_count=None), True)(CUDAGraphMode.NONE)

    monkeypatch.setattr(CudaGraphManager, "capture", capture)
    decode_runner._CaptureTail.capture(manager, lambda desc, warmup: lambda mode: trace.append("call"))
    assert trace == ["call", ("tail", 24, True), "call", ("tail", 24, False), "call"]


def batch_and_tail():
    idx = torch.tensor([4, 1], dtype=torch.long)
    batch = NS(num_reqs=2, num_reqs_after_padding=4, num_tokens=12,
               num_scheduled_tokens=np.array([6, 6]), num_draft_tokens=10,
               num_draft_tokens_per_req=np.array([5, 5]), has_prefill=False,
               has_structured_output_reqs=False, idx_mapping=idx, idx_mapping_np=idx.numpy())
    sampler = NS(needs_logits_processing=np.zeros(5, dtype=bool),
                 get_logprobs_dims=lambda _: None)
    tail = VerifyTail.__new__(VerifyTail)
    tail.results = {FULL: (torch.arange(24).view(4, 6), torch.arange(4), torch.arange(4))}
    tail.sampler = sampler
    tail.indices = torch.full((5,), 3)
    tail.snapshots = []
    tail.reset()
    return batch, tail


@pytest.mark.parametrize("change", [
    {"has_prefill": True}, {"has_structured_output_reqs": True},
    {"num_scheduled_tokens": np.array([7, 5])},
    {"num_draft_tokens_per_req": np.array([4, 6])},
    {"num_tokens": 11}, {"num_draft_tokens": 8}, {"num_reqs_after_padding": 3},
])
def test_mixed_or_ineligible_batches_preserve_core_sample(change):
    batch, tail = batch_and_tail()
    vars(batch).update(change)
    tail.stage(FULL, batch)
    assert tail.pending is None


def test_processing_logprobs_or_grammar_fall_back():
    batch, tail = batch_and_tail()
    tail.sampler.needs_logits_processing[4] = True
    tail.stage(FULL, batch)
    assert tail.pending is None
    tail.sampler.needs_logits_processing[4] = False
    tail.sampler.get_logprobs_dims = lambda idx: (0, 0)
    tail.stage(FULL, batch)
    assert tail.pending is None
    tail.sampler.get_logprobs_dims = lambda idx: None
    tail.stage(FULL, batch)
    hidden = object()
    tail.publish(FULL, hidden)
    assert tail.take(batch, hidden, object()) is None
    assert tail.take(batch, hidden, None) is None


def test_only_same_replay_instance_can_be_consumed_once():
    batch, tail = batch_and_tail()
    hidden = object()
    tail.stage(FULL, batch)
    assert tail.indices.tolist() == [4, 1, 0, 0, 3]
    tail.publish(replace(FULL, num_tokens=6, num_reqs=1), hidden)
    assert tail.take(batch, hidden, None) is None
    for cloned_batch, cloned_hidden in ((NS(**vars(batch)), hidden), (batch, object())):
        tail.stage(FULL, batch)
        tail.publish(FULL, hidden)
        assert tail.take(cloned_batch, cloned_hidden, None) is None
    tail.stage(FULL, batch)
    tail.publish(FULL, hidden)
    result, counts, rejected = tail.take(batch, hidden, None)
    assert tail.take(batch, hidden, None) is None
    for buf in tail.results[FULL]:
        buf.zero_()
    assert counts.tolist() == rejected.tolist() == [0, 1]
    assert torch.equal(result.sampled_token_ids, torch.arange(12).reshape(2, 6))


def test_vp4_preserves_full_vocab_order(monkeypatch):
    dist = vocab_parallel.dist
    weights = torch.arange(32 * 8).view(32, 8).float()
    inputs = torch.arange(4 * 3 * 8).view(4, 3, 8).float()
    group_id = object()

    def gather(dest, local, *, group):
        assert group is group_id and torch.equal(local, inputs[rank])
        dest.copy_(inputs.flatten(0, 1))

    def exchange(dest, local, *, group):
        assert group is group_id
        assert torch.equal(local, inputs.flatten(0, 1) @ weights.chunk(4)[rank].T)
        dest.copy_(torch.cat([inputs[rank] @ w.T for w in weights.chunk(4)]))

    monkeypatch.setattr(dist, "all_gather_single", gather, raising=False)
    monkeypatch.setattr(dist, "all_to_all_single", exchange)
    for rank in range(4):
        plan = vocab_parallel.VocabParallel(None, group_id, weights.chunk(4)[rank])
        assert torch.equal(plan.project(inputs[rank]), inputs[rank] @ weights.T)


def test_disagreeing_rank_prevents_group_creation(monkeypatch):
    from vllm.distributed import parallel_state

    dp = NS(world_size=8, ranks=list(range(8)), cpu_group=object())
    runner = NS(get_model=lambda: None, get_draft_model=lambda: None, device="cpu",
                model_config=NS(dtype=torch.bfloat16))
    dist = vocab_parallel.dist
    monkeypatch.setattr(parallel_state, "get_dp_group", lambda: dp)
    monkeypatch.setattr(dist, "get_world_size", lambda: 8)
    monkeypatch.setattr(vocab_parallel, "plain_head", lambda *args: True)

    def reduce(flag, op, group):
        assert group is dp.cpu_group and op == dist.ReduceOp.MIN and flag.item() == 1
        flag.zero_()

    monkeypatch.setattr(dist, "all_reduce", reduce)
    monkeypatch.setattr(dist, "new_group", Mock(side_effect=AssertionError))
    assert vocab_parallel.prepare_projection(runner, True) is None
    dist.new_group.assert_not_called()


def test_shutdown_releases_both_graphs_before_communicator(monkeypatch):
    events = []
    runner = decode_runner.DecodeRunner.__new__(decode_runner.DecodeRunner)
    runner.device = "cuda"
    runner._projection = NS(close=lambda: events.append("comm"))
    runner.cudagraph_manager = NS(release_graphs=lambda: events.append("target"))
    runner.speculator = NS(query_cudagraph_manager=NS(release_graphs=lambda: events.append("draft")))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: events.append("sync"))
    monkeypatch.setattr(GPUModelRunner, "shutdown", lambda _: events.append("core"))
    runner.shutdown()
    assert events == ["sync", "target", "draft", "core", "comm"]


def test_only_unmodified_full_vocab_rejection_is_folded():
    from hcu_vllm_das.dsv41 import verify_tail as vt

    sampler = vt.Sampler.__new__(vt.Sampler)
    sampler.compute_nans = sampler.return_sampling_mask = False
    reject = vt.RejectionSampler.__new__(vt.RejectionSampler)
    reject.sampler = sampler
    reject.watermark_key = None
    reject.use_block_verification = reject.enable_adaptive_verification = False
    reject.fly_window_size = 0
    reject.num_speculative_steps = 5
    spec = vt.DSparkSpeculator.__new__(vt.DSparkSpeculator)
    spec.sample_from_anchor = True
    spec.draft_logits = object()
    spec._d2t_scatter_index = spec._draft_topk = spec.draft_watermarker = None
    runner = NS(sampler=sampler, rejection_sampler=reject, speculator=spec,
                model_state=NS(num_new_sampled_tokens_per_step=1),
                batch_sharder=None, adaptive_verification=None, vocab_size=129280)
    assert vt.supports_verify(runner)
    for owner, field, value in (
        (sampler, "apply_sampling_params", sampler.apply_sampling_params),
        (reject, "_verify", reject._verify),
        (reject, "_verify_in_chunks", reject._verify_in_chunks),
        (reject, "use_block_verification", True),
        (reject, "fly_window_size", 2),
        (reject, "watermark_key", object()),
        (sampler, "compute_nans", True),
        (sampler, "return_sampling_mask", True),
        (spec, "draft_logits", None),
        (spec, "sample_from_anchor", False),
        (spec, "_draft_topk", 8),
        (spec, "_d2t_scatter_index", object()),
        (spec, "draft_watermarker", object()),
        (runner, "batch_sharder", object()),
        (runner, "adaptive_verification", object()),
    ):
        original = vars(owner).copy()
        setattr(owner, field, value)
        assert not vt.supports_verify(runner), field
        vars(owner).clear()
        vars(owner).update(original)
