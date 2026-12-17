# DSpark verify and vocabulary projection on gfx938

The vLLM 0.33 V2 runner already captures proposal generation, including the
five ordered Markov steps, in the DSpark DFlash graph. This change puts the
draft vocabulary projection in that graph and appends the target projection
and Core rejection kernels to uniform target FULL graphs. Target and draft
keep their own graph, KV writes and sampling state. Core still owns scheduler
updates, accepted lengths, request commit and async output copies.

## Scope

The runner is selected for single-node V4.1 W4A8, TP1, PP1, DP8 with EP8,
DeepEP low latency and five probabilistic DSpark drafts. PCP and DCP are one.
It requires graph capture with separate FULL decode graphs, fixed verification
lengths and no LoRA, sleep, microbatching or elastic EP. The existing launch
configuration is sufficient. Eager and PIECEWISE execution stay with Core.

* A shared, unquantized, unpadded BF16 head of shape `[129280, 5120]` allows
  two groups of four adjacent DP ranks. Each group gathers the padded hidden
  rows, multiplies them by a live slice of 32,320 vocabulary rows per worker
  and returns the logits to their owners via all-to-all. The vocabulary
  columns are reassembled in their original order. All eight workers vote on
  admission before either capture. Both projections use Core's synchronized
  graph sizes, including ranks with no real requests. Above 60 rows the graph
  uses the existing head locally. The full weights remain available for eager
  execution and in-place updates. An INT8 head, a modified processor or an
  unsupported group keeps Core projection and sampling.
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

Run the host tests on a vLLM 0.33 installation with both packages. The HCU
suite exercises standard and synthetic rejection with the same target and
draft logits, changed request order, variable padding and rotated sampler
buffer addresses.

```bash
python3 -m pytest -q tests/vllm033/test_dspark_verify_graph.py
python3 -m pytest -q tests/vllm033/gfx938/test_dspark_verify_graph_hcu.py
torchrun --standalone --nproc-per-node=8 tests/vllm033/gfx938/probe_dspark_vp.py
```

The eight-device probe first changes a single worker's logits scale and
checks that no worker enters the VP groups. It then checks requalification,
graph replay, independent inputs and an in-place weight change. The maximum
relative L2 error against a local full projection must be below 0.0005.

Check the startup log for `VP4=True profiling=False` and confirm both the
all-gather and the all-to-all for the relevant head shapes in a device trace.
Device profiling changes timings.

For service comparisons, keep the model, eight devices, graph sizes, prompt
and output lengths and request distribution fixed. Compare TPOT and output
tokens per second with profiling disabled. A synthetic acceptance distribution
only measures decode speed. Use real prefill and standard DSpark sampling
for task accuracy. The new reduction order can change BF16 rounding.
