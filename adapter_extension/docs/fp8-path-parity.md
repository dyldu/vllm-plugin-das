# FP8 path parity (gfx938 / 64 CU)

Based on adapter main 790248858c21 and Plugin v0.33.0 16ccf65546d2.

## Coverage

| W4A8 optimization | Channel FP8 path |
| --- | --- |
| Attention RMSNorm + input quantization | New scoped RMSNorm/BF16/token-FP8 handoff to the native CT GEMM, qualified against the loaded norm weight and selected quantizer |
| Shared-expert activation + quantization | Already implemented by shared_act_quant; retained |
| MoE live-row activation/quantization | Already implemented by channel_fp8_runtime, including expert counts/IDs |
| Draft LL receive quantization | FP8 draft uses its existing AG/RS route, which quantizes actual token rows; no INT8 LL receive requantizer is introduced |
| Draft final Post | Existing exact Post kernel now admits the owned Channel-FP8 topology |
| Draft greedy Markov | Admission is independent of INT8 LL transport; the existing loaded-head native-loop qualification remains mandatory |

## Numerical and deployment boundaries

- Install the companion adapter commit for the new RMS handoff. Older adapters retain native RMS; Post and Markov reuse existing adapter capabilities.
- RMS pairing requires gfx938/64CU, H5120, BF16 and 1–64 rows, TP1 owned decoder, native C RMS and an unpadded dynamic per-token FP8 CT consumer. Larger rows retain native RMS + quantization, including prefill. Raw fused arithmetic is checked at larger rows too.
- Public output stays BF16. FP8 codes and FP32 per-token scales are private to the exact output tensor and projection in one decoder call. No process-global activation cache or class replacement is used. Nested scopes, exceptions and threads are checked.
- Native and LightOp quantizers have distinct scale floors and rounding; qualification checks the selected contract bitwise after loading weights. Hooked/overridden quantizers and unversioned inference weights retain native execution. Qualification never runs during capture.
- Draft communication, model weights, GEMM selection, graph buckets and service arguments are unchanged. Greedy fusion requires an unquantized BF16 Markov head, exact native sampling policy and the existing native-loop preflight. Probabilistic/top-k or other unsupported policies retain the native loop.
- The FP8 fusions respect VLLM_HCU_USE_CUSTOM_OPS=0 at startup (restart to change captured policy). Existing CT INT8 admission stays unchanged.
- The INT8 hipBLASLt tuning archive is not used by FP8 arithmetic.

## Validation

46 CPU checks and 54 GPU checks passed on nmz18. GPU tests compare real CT linear outputs and repeated graph replays. The Markov check uses the two BF16 Markov tensors from DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8, not regenerated INT8 weights. This is operator and draft-sampling validation, not a full-model accuracy score.

The isolated CUDA-graph measurements below exclude the serving scheduler, attention, communication and model-level acceptance rate. They do not establish a TPOT gain. Small-batch RMS gains are modest with LightOp; fusion is deliberately bypassed above 64 rows after observing regressions at M96 and higher.

| Operator | Backend | Rows | Native (us) | Fused (us) | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| rms_quant | upstream | 1 | 10.688 | 8.337 | 1.28x |
| rms_quant | upstream | 30 | 10.841 | 8.422 | 1.29x |
| rms_quant | upstream | 48 | 10.872 | 8.479 | 1.28x |
| rms_quant | upstream | 64 | 10.965 | 8.532 | 1.29x |
| rms_quant | lightop | 1 | 7.931 | 7.603 | 1.04x |
| rms_quant | lightop | 30 | 7.990 | 7.608 | 1.05x |
| rms_quant | lightop | 48 | 8.091 | 7.666 | 1.06x |
| rms_quant | lightop | 64 | 8.150 | 7.708 | 1.06x |
| draft_final_post | BF16 | 1 | 16.048 | 1.904 | 8.43x |
| draft_final_post | BF16 | 30 | 124.942 | 5.347 | 23.37x |
| draft_final_post | BF16 | 48 | 194.690 | 4.134 | 47.09x |
| draft_final_post | BF16 | 64 | 258.970 | 5.176 | 50.03x |
