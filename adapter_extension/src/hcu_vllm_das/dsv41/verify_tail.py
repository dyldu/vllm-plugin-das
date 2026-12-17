# SPDX-License-Identifier: Apache-2.0
"""Capture the native one-chunk, no-logits-processing DSpark verification."""
import numpy as np
import torch

from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
from vllm.v1.worker.gpu.sample.output import SamplerOutput
from vllm.v1.worker.gpu.sample.sampler import Sampler
from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator
from vllm.v1.worker.gpu.spec_decode.rejection_sampler import (
    RejectionSampler, gather_draft_sampled, get_max_chunk_logits, rejection_sample,
)


def supports_verify(runner):
    from ..quantization.v41_int8_consumer import original_method

    sampler = runner.sampler
    reject = runner.rejection_sampler
    return (
        type(sampler) is Sampler and type(reject) is RejectionSampler
        and original_method(sampler, "apply_sampling_params", Sampler.apply_sampling_params)
        and original_method(reject, "_verify", RejectionSampler._verify)
        and original_method(reject, "_verify_in_chunks", RejectionSampler._verify_in_chunks)
        and reject.sampler is sampler and not sampler.compute_nans
        and not sampler.return_sampling_mask and reject.watermark_key is None
        and not reject.use_block_verification and not reject.fly_window_size
        and not reject.enable_adaptive_verification and reject.num_speculative_steps == 5
        and runner.adaptive_verification is None and runner.batch_sharder is None
        and runner.model_state.num_new_sampled_tokens_per_step == 1
        and type(runner.speculator) is DSparkSpeculator
        and runner.speculator.sample_from_anchor
        and runner.speculator.draft_logits is not None
        and runner.speculator._d2t_scatter_index is None
        and runner.speculator._draft_topk is None
        and runner.speculator.draft_watermarker is None
        and runner.vocab_size == 129280 and get_max_chunk_logits(runner.vocab_size) >= 252
    )


def uniform_verify(batch, padded_reqs):
    # Core places logits at [query_end - num_logits, query_end). With
    # six queries and five drafts per row this is the identity permutation.
    n = batch.num_reqs
    return (
        0 < n <= padded_reqs and batch.num_tokens == 6 * n
        and batch.num_reqs_after_padding == padded_reqs
        and not batch.has_prefill and not batch.has_structured_output_reqs
        and batch.num_draft_tokens == 5 * n
        and np.all(batch.num_scheduled_tokens == 6)
        and np.all(batch.num_draft_tokens_per_req == 5)
    )


class VerifyTail:
    def __init__(self, runner, projection):
        self.inputs = runner.input_buffers
        self.sampler = runner.sampler
        self.reject = runner.rejection_sampler
        self.draft_logits = runner.speculator.draft_logits
        self.projection = projection
        self.head = runner.model.compute_logits
        self.results = {}
        device = runner.device
        self.indices = torch.zeros(runner.max_num_reqs, dtype=torch.long, device=device)
        # UvaBackedTensor rotates its address on updates. Keep the graph's
        # device addresses fixed and copy from the current pool entry per step.
        self.snapshots = [
            (state, torch.zeros_like(state.gpu, device=device)) for state in (
                self.sampler.req_states.prefill_len,
                self.sampler.sampling_states.temperature,
                self.sampler.sampling_states.seeds,
            )
        ]
        self.prefill, self.temperature, self.seeds = (s for _, s in self.snapshots)
        self.rows = torch.arange(252, dtype=torch.int64, device=device)
        self.local = self.rows.int() % 6
        self.cu = torch.arange(0, 253, 6, dtype=torch.int32, device=device)
        self.reset()

    def reset(self):
        self.pending = self.ready = None

    def record(self, desc, hidden, warmup):
        rows = desc.num_tokens
        n = desc.num_reqs
        if self.projection is not None and self.projection.supports(rows):
            logits = self.projection.project(hidden)
        else:
            logits = self.head(hidden)
        idx = self.indices[:n]
        expanded = idx.repeat_interleave(6)
        local = self.local[:rows]
        cu = self.cu[:n + 1]
        ids, pos = gather_draft_sampled(
            self.inputs.input_ids, self.inputs.positions, self.rows[:rows],
            expanded, local, self.prefill,
        )
        # Unused / placeholder rows also execute. Keep all device accesses
        # valid even for padding left behind by a multimodal prefill.
        ids.masked_fill_(ids >= logits.shape[1], -1)
        sampled, count = rejection_sample(
            logits, self.draft_logits, ids, cu, pos, idx, expanded, local,
            self.temperature, self.seeds, 5, self.reject.synthetic_conditional_rates,
            use_fp64=self.sampler.use_fp64_gumbel,
        )
        count, rejected = get_num_sampled_and_rejected(
            count, self.inputs.seq_lens, cu, idx, self.prefill,
        )
        if not warmup:
            self.results[desc] = sampled, count, rejected

    def stage(self, desc, batch):
        self.reset()
        if desc not in self.results or not uniform_verify(batch, desc.num_reqs):
            return
        indices = batch.idx_mapping_np
        if (np.any(self.sampler.needs_logits_processing[indices])
                or self.sampler.get_logprobs_dims(indices) is not None):
            return
        n = batch.num_reqs
        self.indices[:n].copy_(batch.idx_mapping)
        if n < desc.num_reqs:
            self.indices[n:desc.num_reqs].zero_()
        for state, buf in self.snapshots:
            buf.copy_(state.gpu)
        self.pending = desc, batch

    def publish(self, desc, hidden):
        staged = self.pending
        self.reset()
        if staged is not None and staged[0] == desc:
            self.ready = staged[1], hidden, self.results[desc]

    def take(self, batch, hidden, grammar):
        ready = self.ready
        self.reset()
        if (ready is None or grammar is not None
                or ready[0] is not batch or ready[1] is not hidden):
            return None
        # Async output copies can outlive a replay. Return owned tensors,
        # excluding any trailing requests added by DP graph padding.
        tokens, count, rejected = (v[:batch.num_reqs].clone() for v in ready[2])
        output = SamplerOutput(sampled_token_ids=tokens, logprobs_tensors=None,
                               num_nans=None, num_sampled=count, num_rejected=rejected)
        return output, count, rejected
