# SPDX-License-Identifier: Apache-2.0
"""Compare the folded graph with Core rejection on the same logits and RNG keys."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch


@pytest.mark.hcu
@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip),
                    reason="requires HCU graph replay")
@pytest.mark.parametrize("method", ["standard", "synthetic"])
@torch.inference_mode()
def test_verify_graph_uses_current_request_state(method):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    from hcu_vllm_das.dsv41.verify_tail import VerifyTail

    device = torch.device("cuda", torch.cuda.current_device())
    generator = torch.Generator(device=device).manual_seed(773)
    slots, padded, vocab = 7, 4, 129280
    rows = padded * 6
    desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, rows, padded, 6)

    def state(dtype):
        return NS(gpu=torch.zeros(slots, device=device, dtype=dtype))

    sampler = Sampler.__new__(Sampler)
    sampler.compute_nans = sampler.return_sampling_mask = sampler.use_fp64_gumbel = False
    sampler.needs_logits_processing = np.zeros(slots, dtype=bool)
    sampler.logprobs_mode = "raw_logprobs"
    sampler.logprob_token_ids_state = NS(max_num_token_ids=lambda _: 0)
    sampler.req_states = NS(prefill_len=state(torch.int32))
    sampler.sampling_states = NS(temperature=state(torch.float32), seeds=state(torch.long),
                                 max_num_logprobs=lambda _: NO_LOGPROBS)
    spec = NS(num_speculative_tokens=5, enable_adaptive_verification=False,
              rejection_sample_method=method, fly_entropy_threshold=.3, fly_entropy_top_k=3,
              synthetic_acceptance_rates=[.6] * 5)
    reject = RejectionSampler(sampler, spec, device)
    target = torch.randn(rows, vocab, device=device, generator=generator, dtype=torch.bfloat16)
    draft = torch.randn(slots, 5, vocab, device=device, generator=generator)
    inputs = NS(input_ids=torch.zeros(rows, device=device, dtype=torch.int32),
                positions=torch.arange(rows, device=device),
                seq_lens=torch.full((padded,), 50, device=device, dtype=torch.int32))
    runner = NS(sampler=sampler, rejection_sampler=reject, input_buffers=inputs, device=device,
                speculator=NS(draft_logits=draft), max_num_reqs=slots,
                model=NS(compute_logits=lambda x: x))
    tail = VerifyTail(runner, None)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        tail.record(desc, target, True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tail.record(desc, target, False)
        prior = None
        for i, order in enumerate(([2, 6, 4], [1], [6, 4, 0, 1], [5, 3, 0])):
            n = len(order)
            idx = torch.tensor(order, device=device, dtype=torch.long)
            cu = np.arange(0, 6 * n + 1, 6, dtype=np.int32)
            batch = NS(num_reqs=n, num_reqs_after_padding=padded, num_tokens=n * 6,
                       num_scheduled_tokens=np.full(n, 6), num_draft_tokens=5 * n,
                       num_draft_tokens_per_req=np.full(n, 5), has_prefill=False,
                       has_structured_output_reqs=False, idx_mapping=idx,
                       idx_mapping_np=np.array(order), logits_indices=torch.arange(n * 6, device=device),
                       cu_num_logits=torch.from_numpy(cu).to(device), cu_num_logits_np=cu,
                       expanded_idx_mapping=idx.repeat_interleave(6),
                       expanded_local_pos=torch.arange(n * 6, device=device, dtype=torch.int32) % 6,
                       seq_lens_cpu_upper_bound=inputs.seq_lens.cpu(), **vars(inputs))
            # Replace all three addresses between replays, including a
            # placeholder row on a step beginning before the prefill boundary.
            sampler.sampling_states.temperature.gpu = ((torch.arange(slots, device=device) + i) % 2).float()
            sampler.sampling_states.seeds.gpu = torch.arange(slots, device=device) + i * 47
            sampler.req_states.prefill_len.gpu = torch.full((slots,), 10, device=device, dtype=torch.int32)
            sampler.req_states.prefill_len.gpu[order[0]] = 34
            target.normal_(generator=generator)
            draft.normal_(generator=generator)
            inputs.positions.add_(7)
            inputs.input_ids.random_(0, vocab, generator=generator)
            inputs.input_ids.view(padded, 6)[:n, 1:] = target.argmax(-1).view(padded, 6)[:n, :5]
            expected = reject(target[:n * 6], batch, draft)
            tail.stage(desc, batch)
            graph.replay()
            tail.publish(desc, target)
            result, counts, rejected = tail.take(batch, target, None)
            assert tail.take(batch, target, None) is None
            assert torch.equal(counts, expected.num_sampled)
            assert torch.equal(rejected, expected.num_rejected)
            live = torch.arange(6, device=device)[None, :] < counts[:, None]
            assert torch.equal(result.sampled_token_ids[live], expected.sampled_token_ids[live])
            if prior is not None:
                assert torch.equal(prior[0], prior[1])
            prior = (result.sampled_token_ids, result.sampled_token_ids.clone())
    torch.cuda.current_stream().wait_stream(stream)


@pytest.mark.hcu
@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip),
                    reason="vLLM AMD model import probes the active GPU")
def test_draft_projection_only_within_capture_and_for_current_draft(monkeypatch):
    from hcu_vllm_das.dsv41 import vocab_parallel
    from hcu_vllm_das.models.dsv41_dspark import HcuDSparkDeepseekV41ForCausalLM as Draft

    monkeypatch.setattr(Draft.__base__, "compute_draft_logits", lambda self, x: x + 2)
    draft = Draft.__new__(Draft)
    torch.nn.Module.__init__(draft)
    draft.model = NS(norm=lambda x: x * 3)
    other = Draft.__new__(Draft)
    x = torch.ones(60, 2)
    projection = vocab_parallel.VocabParallel(draft, None, None)
    projection.project = lambda x: x * 5
    token = vocab_parallel.draft_projection.set(projection)
    try:
        assert torch.equal(draft.compute_draft_logits(x), x * 15)
        assert torch.equal(other.compute_draft_logits(x), x + 2)
        large = torch.ones(65, 2)
        assert torch.equal(draft.compute_draft_logits(large), large + 2)
    finally:
        vocab_parallel.draft_projection.reset(token)
    assert torch.equal(draft.compute_draft_logits(x), x + 2)
