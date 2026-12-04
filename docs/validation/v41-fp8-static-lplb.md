# V4.1 Channel-FP8 static LPLB import

This experimental plugin path imports a frozen SGLang physical expert placement
and its offline LP token masses. It changes the physical replica selected for
each existing logical top-k route. Logical expert choices, routing weights,
checkpoint values, native attention and the model forward remain owned by their
existing implementations. It performs no online count reduction, LP solve or
expert relocation.

## Artifact contract

The tensor-only PT dictionary contains `physical_to_logical_map` and
`physical_mass`, both shaped `[layers, physical_experts]`. The first tensor is
int32/int64; the second contains finite nonnegative floating masses. Every
logical expert must have at least one physical replica. The conditional
probability of physical slot `p` for logical expert `e` is its mass divided by
the sum of masses of all slots mapped to `e`. A zero-mass logical expert samples
uniformly over its valid replicas. The importer builds compact replica tables
and CDFs once on CPU and retains an immutable snapshot.

The source solver EP must be known from `ep_size` inside the PT, its adjacent
`.json` sidecar, or the explicit `static_probs_ep_size` configuration. Multiple
declarations must agree. The importer does not infer topology from a filename.
Its runtime EP must equal the source EP: EP16 probabilities cannot be reused
directly on EP8, even if the placement tensor has the same shape. Physical slots
belong to equal contiguous rank blocks of width `physical_experts / EP`.

The full PT SHA-256, including the masses, is included in the placement
fingerprint checked across EP ranks. Construction validates and retains the
artifact before expert allocation; checkpoint fan-out and routing reuse that
same object. Replacing the file later does not refresh the running model.

## Explicit offline EP conversion

Run from this checkout with the plugin installed, or expose its Python source
for the offline command below. For a confirmed EP16 source with 384 logical
experts, solve again for EP8 on CPU:

```bash
PYTHONPATH="$PWD/adapter_extension/src${PYTHONPATH:+:$PYTHONPATH}" \
python tools/recompute_static_lplb.py \
  --input /path/to/lplb_decode_ep16_r32.pt \
  --output /path/to/lplb_decode_ep8_r32.pt \
  --source-ep-size 16 \
  --target-ep-size 8 \
  --num-logical-experts 384
```

The offline helper requires PyTorch, NumPy and SciPy. It keeps the physical
placement, aggregates the old masses to recover logical demand, then minimizes
the maximum target-rank mass with `scipy.optimize.linprog`. It writes target
`ep_size` and source provenance into a new PT file and refuses to overwrite an
existing output. If source PT/sidecar metadata already declare EP16, the source
argument is optional. This conversion preserves the old workload statistics;
new workload calibration remains separate work.

## Opt-in runtime configuration

The current reviewed admission is V4.1 Channel-FP8 with 40 MoE layers, 384 logical
experts, top-k 6, hidden size 5120 and expert intermediate size 2304. It requires
TP1/DP8/EP8/PCP1/PP1/DCP1, the V2 runner, DeepEP low latency, and the owned
DeepGEMM method. The default behavior remains unchanged until this opt-in is set:

```bash
export VLLM_HCU_DSV41_STATIC_LPLB=1
export VLLM_USE_V2_MODEL_RUNNER=1
```

Add the following to the established ordinary-FP8 launch configuration, using
the converted file and its actual redundancy count:

```bash
--tensor-parallel-size 1 --data-parallel-size 8 \
--enable-expert-parallel --expert-placement-strategy linear \
--all2all-backend deepep_low_latency --moe-backend deep_gemm \
--additional-config '{"hcu_static_eplb":{"static_probs_path":"/path/to/lplb_decode_ep8_r32.pt","num_redundant_experts":32,"static_dispatch_policy":"weighted"}}'
```

When importing a legacy EP8 PT without PT/sidecar topology metadata, add
`"static_probs_ep_size":8` only after confirming its actual solver EP. The PT
placement also supplies the expert weight fan-out plan; `expert_map_path` is
mutually exclusive with `static_probs_path`. Global online EPLB, elastic EP,
expert-weight filtering, LoRA, DBO, fault tolerance, monokernel and routing
simulation are outside this admission. The native DSpark drafter retains its
own expert placement.

The established FP4 indexer selection, when applicable, retains its existing
decoder class, attention provider and post-construction bindings. The static
factory changes only its routed expert placement. Native indexer configurations
continue through the native decoder path.

## Validation and remaining work

CPU artifact tests cover safe `weights_only=True` CPU loading, exact dimensions
and expert coverage, nonuniform replica CDFs, boundary selection, zero-mass
fallback, padding, logical route/weight preservation, immutable snapshots,
mass-sensitive hashes, invalid data and EP16-to-EP8 rejection. Two additional
SciPy tests check re-solving under changed rank boundaries and all-zero history.
The reproducible CPU run record is at
`/public2/home/duyunlong/run/fp8_lplb_20261204/artifact_cpu/record.json`; its
`run_checks.py` saves exact commands, environments and separate logs. These
checks hide all GPUs and do not execute a model.

The user's referenced `/home/lplb_decode_ep16_r32.pt` was not found in the bounded
local/nmz10 host checks or at that exact path in the four existing nmz10 SGLang
containers. Its actual location and contents remain pending. The examples above
use placeholder paths. Full-model loading, output correctness and quality,
64K-input/1K-output timing, the historical approximately 73 ms step, dispatch
latency, TPOT and output throughput have not been established by these CPU
checks. Device kernel and graph replay validation are recorded separately.

Device qualification on nmz107 with the v0.33.0/DTK2610 image also passed:

- 15 router tests, including unequal shares, padding, 33 replicas, changed
  inputs and random-state advancement under graph replay.
- An eight-rank FP8 dispatch / masked GEMM / SiLU / combine probe at 416
  physical experts and 52 local experts passed all nine balanced, random and
  hotspot cases with local token counts 7, 42 and 48, including changed-state
  eager/graph comparisons.
- A separate eight-rank integration probe used the production weighted mapper,
  Channel-FP8 prepare and Core finalize. Across the same three token counts and
  three replay states, physical-to-logical identity, all-rank receive counts,
  received FP8 values and known logical combine outputs matched exactly.

These probes use synthetic layouts and values. They validate the device ABI
and routing integration, and do not establish full-model accuracy or speed.
Their records are under
`run/dsv4.1/033/fp8_lplb_20261204/{router_gpu_initial.log,abi52_synthetic_attempt2,weighted_ll_probe_initial}`.
The final runtime/static regression CPU suite passed 95 tests; the pre-existing
FP8 numerical replay passed 9/9. Test sets in the individual logs overlap and
must not be added into a single count.
