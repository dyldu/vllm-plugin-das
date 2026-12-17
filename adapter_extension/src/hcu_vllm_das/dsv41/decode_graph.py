# SPDX-License-Identifier: Apache-2.0
"""V4.1 DSpark verify graphs. Do not import Torch when installing the seam."""


def matches(config):
    from ..dspark_graph import native_decode_dspark

    if not native_decode_dspark(config):
        return False
    model = config.model_config
    parallel = getattr(config, 'parallel_config', None)
    spec = config.speculative_config
    return (
        model.hf_config.model_type == "deepseek_v41"
        and getattr(model, "quantization", None) == "hcu_dsv41_ct_w4a8"
        and getattr(config, "use_v2_model_runner", False)
        and not getattr(model, "enforce_eager", False)
        and not getattr(model, "enable_sleep_mode", False)
        and getattr(config, "lora_config", None) is None
        and getattr(parallel, "data_parallel_size", None) == 8
        and getattr(parallel, "enable_expert_parallel", False)
        and getattr(parallel, "all2all_backend", None) == "deepep_low_latency"
        and (getattr(parallel, "tensor_parallel_size", None),
             getattr(parallel, "pipeline_parallel_size", None),
             getattr(parallel, "prefill_context_parallel_size", None),
             getattr(parallel, "decode_context_parallel_size", None)) == (1, 1, 1, 1)
        and getattr(parallel, "data_parallel_size_local", None) == 8
        and not getattr(parallel, "enable_dbo", False)
        and not getattr(parallel, "use_ubatching", False)
        and not getattr(parallel, "enable_elastic_ep", False)
        and getattr(spec, "num_speculative_tokens", None) == 5
        and getattr(spec, "draft_sample_method", None) == "probabilistic"
        and not getattr(spec, "num_speculative_tokens_per_batch_size", None)
        and not getattr(spec, "enable_adaptive_verification", False)
    )


def create(config, device):
    from .decode_runner import DecodeRunner

    return DecodeRunner(config, device)


def install():
    from hcu_adapter.bridges.vllm_model_runner import register_model_runner_factory

    register_model_runner_factory("das-hcu-v41-dspark-verify", matches=matches, create=create)
