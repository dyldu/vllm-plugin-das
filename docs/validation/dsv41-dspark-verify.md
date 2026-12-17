# DSpark verification on gfx938

The vLLM 0.33 V2 runner already captures proposal generation, including the
five ordered Markov steps, in the DSpark DFlash graph. This change appends the target projection
and Core rejection kernels to uniform target FULL graphs. Target and draft
keep their own graph, KV writes and sampling state. Core still owns scheduler
updates, accepted lengths, request commit and async output copies.

## Scope

The runner is selected for single-node V4.1 W4A8, TP1, PP1, DP8 with EP8,
DeepEP low latency and five probabilistic DSpark drafts. PCP and DCP are one.
It requires graph capture with separate FULL decode graphs, fixed verification
lengths and no LoRA, sleep, microbatching or elastic EP. The existing launch
configuration is sufficient. Eager and PIECEWISE execution stay with Core.

* Capture requires the original shared BF16 LM head, no hooks, an unchanged
  sampler and one-chunk verification. The target uses Core's own projection.
* For uniform six-token verification, the live logits rows are exactly the
  unpadded prefix. The runner copies the current slot map, prefill lengths,
  temperature and seeds into fixed-address storage before replay. It uses the
  unmodified Core draft-token gather, rejection sampler kernels and count
  calculation. A result belongs to one replay, input batch and hidden-state
  object. Only its live prefix is copied out for async use.
* Structured output, logprobs, logits processing, mixed batches and a late
  grammar mask keep native sampling. A captured graph still executes its tail
  in these cases and discards its result. The tail never commits tokens or
  advances mutable RNG state. Block and FLY verification, watermarking,
  adaptive verification and reduced-vocabulary drafting are excluded.

## Validation

Run the host tests with vLLM 0.33 and the V4.1 Adapter and Plugin packages. The HCU
suite exercises standard and synthetic rejection with the same target and
draft logits, changed request order, variable padding and rotated sampler
buffer addresses.

```bash
python3 -m pytest -q tests/vllm033/test_dspark_verify_graph.py
python3 -m pytest -q tests/vllm033/gfx938/test_dspark_verify_graph_hcu.py
```

A startup log reports the number of captured verify graphs. Use the line
with `profiling=False`. Confirm actual use separately by checking that the
target model and its rejection kernel share a graph launch in a device trace.

For service comparisons, keep the model, eight devices, graph sizes, prompt
and output lengths and request distribution fixed. Compare TPOT and output
tokens per second with profiling disabled. A synthetic acceptance distribution
only measures decode speed. Use real prefill and standard DSpark sampling
for task accuracy.
