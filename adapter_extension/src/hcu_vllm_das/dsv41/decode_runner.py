# SPDX-License-Identifier: Apache-2.0
"""Add the DSpark verify tail to the V2 target graph, keeping Core dispatch."""
import torch
from hcu_adapter.infra.native_namespace import bind_native
from vllm import envs
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager, ModelCudaGraphManager
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from .verify_tail import VerifyTail, supports_verify
from .vocab_parallel import draft_projection, prepare_projection

logger = init_logger(f"vllm.{__name__}")


def _verify_graph(desc):
    return (desc.cg_mode == CUDAGraphMode.FULL and desc.num_ubatches == 1
            and desc.uniform_token_count == 6 and desc.num_reqs is not None
            and 0 < desc.num_tokens == 6 * desc.num_reqs <= 252)


class _CaptureTail(CudaGraphManager):
    """Wrap Core's own forward factory, including its warmup and output copy."""
    tail = None

    def capture(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
        def create(desc, warmup):
            forward = create_forward_fn(desc, warmup=warmup)
            if self.tail is None or not _verify_graph(desc):
                return forward

            def wrapped(mode):
                result = forward(mode)
                self.tail.record(desc, self.hidden_states[:desc.num_tokens], warmup)
                return result

            return wrapped

        super().capture(create, progress_bar_desc)


class VerifyManager(ModelCudaGraphManager, _CaptureTail):
    def run_fullgraph(self, desc):
        result = super().run_fullgraph(desc)
        if self.tail is not None:
            self.tail.publish(desc, result[0] if isinstance(result, tuple) else result)
        return result

    def release_graphs(self):
        super().release_graphs()
        self.tail = None


class DecodeRunner(GPUModelRunner):
    # Private namespace, as in dsv4_runner. Core retains ownership of KV
    # allocation, profile cleanup, DP synchronization and graph dispatch.
    initialize_kv_cache = bind_native(
        GPUModelRunner.initialize_kv_cache, {"ModelCudaGraphManager": VerifyManager},
    )

    @torch.inference_mode()
    def capture_model(self, *, profile_only=False):
        manager = self.cudagraph_manager
        if (not manager.needs_capture()
                or manager.cudagraph_mode.decode_mode() != CUDAGraphMode.FULL
                or not manager.cudagraph_mode.separate_routine()):
            return super().capture_model(profile_only=profile_only)
        props = torch.cuda.get_device_properties(self.device)
        eligible = (getattr(props, "gcnArchName", "").split(":")[0] == "gfx938"
                    and not envs.VLLM_BATCH_INVARIANT and supports_verify(self))
        projection = prepare_projection(self, eligible, getattr(self, "_projection", None))
        if projection is not None:
            self._projection = projection
        manager.tail = VerifyTail(self, projection) if projection is not None else None
        token = draft_projection.set(projection)
        try:
            size = super().capture_model(profile_only=profile_only)
        finally:
            draft_projection.reset(token)
        logger.info("HCU DSpark verify graphs=%d VP4=%s profiling=%s",
                    len(manager.tail.results) if manager.tail else 0,
                    projection is not None, profile_only)
        return size

    def execute_model(self, *args, **kwargs):
        # Dummy DP participants may replay a graph without preparing or
        # sampling any local requests. Never consume an earlier replay.
        tail = getattr(self.cudagraph_manager, "tail", None)
        if tail is not None:
            tail.reset()
        return super().execute_model(*args, **kwargs)

    def prepare_inputs(self, scheduler_output, batch_req_state, batch_desc, num_active_loras):
        batch = super().prepare_inputs(
            scheduler_output, batch_req_state, batch_desc, num_active_loras,
        )
        tail = getattr(self.cudagraph_manager, "tail", None)
        if tail is not None:
            tail.stage(batch_desc, batch)
        return batch

    def sample(self, hidden_states, input_batch, grammar_output):
        tail = getattr(self.cudagraph_manager, "tail", None)
        if tail is not None:
            result = tail.take(input_batch, hidden_states, grammar_output)
            if result is not None:
                return result
        return super().sample(hidden_states, input_batch, grammar_output)

    def shutdown(self):
        projection = getattr(self, "_projection", None)
        if projection is not None:
            # RCCL waits for every graph that still references the communicator.
            # Release both managers even if a caller kept a reference to one.
            torch.cuda.synchronize(self.device)
            for manager in (self.cudagraph_manager,
                            getattr(self.speculator, "query_cudagraph_manager", None)):
                if manager is not None:
                    manager.release_graphs()
        super().shutdown()
        if projection is not None:
            projection.close()
            self._projection = None
