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
DeepGEMM method. Select the frozen probabilities before starting the server:

```bash
export VLLM_EXPERIMENTAL_LPLB_STATIC_PROBS=/path/to/lplb_decode_ep8_r32.pt
```

The path itself enables static LPLB, following SGLang's static-probability
interface. No additional boolean switch or `--additional-config` JSON is
required. The file supplies the physical placement and masses; the importer
automatically uses weighted replica selection and derives the redundancy from
`physical_experts - logical_experts`. For this run, 416 physical slots minus
384 logical experts gives 32 redundant slots and 52 local slots per EP rank.
The same validated CPU snapshot sizes allocation, copies checkpoint weights
and scales, and initializes the router; the file is read once per target
configuration. The inherited process environment does not enable target
placement for native DSpark draft configurations.

Keep the established ordinary-FP8 launch settings, including:

```bash
--tensor-parallel-size 1 --data-parallel-size 8 \
--enable-expert-parallel --expert-placement-strategy linear \
--all2all-backend deepep_low_latency --moe-backend deep_gemm
```

The artifact or its adjacent JSON sidecar must identify its source `ep_size`;
it must match runtime EP8. An older file without that metadata must first have
its confirmed source topology recorded or be explicitly converted offline.
The importer never guesses EP from the filename. Changing the environment
path after startup is rejected; replacing file contents does not refresh an
already imported snapshot. Restart the server to select new probabilities.

Global online EPLB, elastic EP, expert-weight filtering, LoRA, DBO, fault
tolerance, monokernel and routing simulation are outside this admission. The
native DSpark drafter retains its own expert placement. The earlier
`VLLM_HCU_DSV41_STATIC_LPLB=1` plus `hcu_static_eplb` JSON entry is retained for
reproducing the frozen measurements below. If both entries are supplied, their
paths and redundancy must agree; static maps/calibration cannot be combined
with the probability environment entry.

The established FP4 indexer selection, when applicable, retains its existing
decoder class, attention provider and post-construction bindings. The static
factory changes only its routed expert placement. Native indexer configurations
continue through the native decoder path.

## Validation results and limits

The environment-only entry passed 183 combined CPU runtime/static/FP4/owner
regression tests, including 40 environment-entry cases. Separate artifact and
offline-conversion tests passed 59 cases. These cover inferred redundancy,
conflicting declarations, rejected topology, one-load snapshots, environment
path changes and target/draft isolation. A CPU check using the actual frozen
EP8/R32 artifact proved bitwise-equal placement, masses, replica tables and
CDFs against the original entry, with one safe load reused for all 40 target
layers and no JSON mutation. These entry checks did not generate model tokens
or initialize a GPU context. Exact commands, source hashes and logs are under
`run/dsv4.1/033/fp8_lplb_env_20261204`.

The final runtime/static regression CPU suite passed 95 tests, including the
existing FP4 decoder composition. Artifact tests cover dimensions, expert
coverage, immutable snapshots, mass-sensitive hashes, nonuniform replica CDFs,
zero-mass fallback, padding, logical route/weight preservation and invalid data.
Offline SciPy tests cover EP16-to-EP8 re-solving and all-zero history. The
pre-existing FP8 source numerical replay passed 9/9 with explicit transport and
GEMM doubles. These test sets overlap and must not be summed.

Device qualification on nmz107 with the v0.33.0/DTK2610 image passed:

- 15 router tests, including unequal shares, padding, 33 replicas, changed
  inputs and RNG advancement during graph replay.
- All nine eight-rank FP8 dispatch / masked GEMM / SiLU / combine cases at 416
  physical experts, 52 local experts and local token counts 7, 42 and 48, with
  balanced, random and hotspot routes and changed-state eager/graph comparisons.
- A separate eight-rank production weighted mapper → Channel-FP8 prepare → Core
  finalize probe. Physical-to-logical identity, receive counts, FP8 values and
  known logical combine outputs matched exactly for three token counts and
  three changed-state graph replays.

These synthetic operator records are under
`run/dsv4.1/033/fp8_lplb_20261204/{router_gpu_initial.log,abi52_synthetic_attempt2,weighted_ll_probe_initial}`.
They qualify the routing/device integration; full-model evidence follows.

Full-model qualification used the ordinary
`/models-qua/DeepSeek-V4.1-Flash-1017-Channel-FP8-w8a8` checkpoint on nmz10 with
eight 144 GiB devices. Baseline plugin commit `1c2cacd9672102c867465d93eb94d5535b5ad520`
and candidate production commit `2778cdafd14062a7536edb11a1d0c56fc82ab999` share
adapter commit `0b841bbfa6c948c99ab4879686fb3bd7b2475899` and the same installed
runtime: vLLM 0.33.0/DTK2610, PyTorch 2.13.0, DeepEP 1.1.1 (`70d2b2`) and
DeepGEMM 2.1.0 (`5a7dc6`). The v0.33.0 image and package identities are frozen in
`runtime_identity.json`; no vendor dependency was replaced for this comparison.

Both arms use TP1/DP8/EP8, DeepEP low latency, DeepGEMM, the V2 runner,
`FULL_AND_PIECEWISE`, DSpark with 5 speculative tokens and the established
MXFP4 indexer. Shared settings are GPU memory utilization 0.85, block size 64,
max sequences 32, max batched tokens 256 and graph capture sizes
`1,4,8,16,32,40,48,64`. No explicit maximum model length is passed; the service
reports its default 1,048,576 tokens. Neither server passes `--seed`, so its
default seed is 0. The EvalScope client seed 42 below is a separate setting.

A new EP8 artifact was built from actual target-decode logical expert counts
on all eight ranks and all 40 MoE layers. The held-out calibration completed
64/64 requests at 65,536 input / 1,024 output / concurrency 56, with input seed
1729; formal performance uses seed 0. Collection used DecodeBenchConnector and
synthetic acceptance `[0.6,0.6,0.6,0.6,0.6]`, with decoder replay disabled only
for the calibration recorder. Formal timing restarts without the recorder and
uses the normal graph configuration. The generated placement has 384 logical
experts, 416 physical slots, 32 redundant slots and 52 local experts per rank.
Its conditional replica table has shape `[40,384,10]`.

Artifact: `artifacts/lplb_decode_ep8_r32_seed1729.pt`, SHA-256
`07ccdd647663add7e889b316965c53dd8e71ff9ec38a08976bec9d2c27c7f10c`.
`actual_calibration_summary.json` preserves all-rank count provenance, importer
validation and theoretical mass balance. This is a newly calibrated artifact;
the user's referenced `/home/lplb_decode_ep16_r32.pt` remains unavailable and
its particular placement/distribution has not been evaluated. The LP mass
balance summary is not a device-time measurement.

HumanEval164 used the complete frozen official task set, real prefill and real
DSpark, temperature 0, EvalScope seed 42 and the fixed ≥156/164 acceptance gate.
DecodeBenchConnector and synthetic acceptance are absent from these accuracy
servers. Both generated answer sets match all 164 prompt hashes and have zero
request errors, truncations or invalid completions.

| Frozen generated answers | Original EvalScope review | Full CPU rejudge |
| --- | ---: | ---: |
| Baseline | 159/164 | 159/164 (96.95%) |
| Candidate | 143/164, including 15 checker timeouts | 158/164 (96.34%) |

The candidate's initial checker timeouts included 12 answers that were
byte-identical to baseline answers originally judged correct. To investigate,
both entire frozen answer sets were rejudged once, without new model requests,
using the same installed `humaneval/utils.py::check_correctness`, identical
answer extraction, and the original 4-second per-problem limit. Concurrency
was controlled and CPU threads limited to one. A recorded safe handoff changed
the scheduling from serial to four concurrent checkers after baseline's first
76 cases; completed verdicts, including failures, were retained and never
rerun. Both final records contain exactly one result for every task. Original
outputs, reviews, timeouts and 143/164 summary remain unchanged. Rejudging has
zero timeouts on either side and retains the real candidate assertion failure
on `HumanEval/93`: one baseline pass is lost and no task is gained. Both full
answer sets satisfy the ≥156 gate under this controlled full-set rejudge.

The baseline evaluator's final report print raised a duplicate `directory`
keyword error after saving its complete accepted summary. The independent
`baseline_accuracy_finalization.json` rechecks that result against the original
prediction/review files. Candidate used `accuracy_v2.py`, whose sole change is
that print statement; an AST comparison, report regression and script hashes
are recorded in `accuracy_v2_cpu_checks.json`. The original frozen evaluator
and benchmark clients remain unchanged.

Accuracy records are under
`run/dsv4.1/033/fp8_lplb_validation_20261204/runs/{baseline,candidate}/accuracy/repeat01_attempt01`;
the independent all-task checker records, original answer/code/source hashes,
executor environment, scheduling boundary and process-exit check are in
`accuracy_cpu_rejudge/{environment.json,environment_continuation.json,scheduling_handoff.json,baseline_all164.jsonl,candidate_all164.jsonl,summary.json,completion.json}`.

The full actual checkpoint was not compared replica by replica or layer by
layer at the logit level. The extra HumanEval failure is a measured quality
difference whose generation cause remains unresolved; the synthetic operator
checks and passing quality threshold do not prove full-model bitwise equality.

The fixed 65,536-input / 1,024-output / concurrency-56 comparison completed
exactly three unprofiled trials and three profiles per arm. Unprofiled TPOT uses
all 192 requests per arm; throughput is the median of three trials. Profiles
use complete common windows on all eight ranks, with no outlier removal.
The wall-step boundary is VERIFY start to the next VERIFY start, including
sampling, state updates and DSpark.

| Metric | Baseline | Static LPLB | Change |
| --- | ---: | ---: | ---: |
| Wall step | 73.0963 ms | 71.7081 ms | -1.90% |
| Slowest-rank median step | 73.1066 ms | 71.7194 ms | -1.90% |
| TPOT P50 | 17.9744 ms | 17.7330 ms | -1.34% |
| TPOT P95 | 19.2495 ms | 18.8937 ms | -1.85% |
| Output throughput | 1883.01 tok/s | 1893.55 tok/s | +0.56% |
| DeepEP dispatch activity | 4.8110 ms | 4.2290 ms | -12.10% |
| DeepEP combine activity | 7.7654 ms | 6.1923 ms | -20.26% |
| Target masked FP8 GEMM activity | 22.2094 ms | 22.3669 ms | +0.71% |

All planned requests completed successfully. The frozen +2% TPOT P50/P95 SLA
passed. The 15% wall-step target **failed** for both the median and slowest-rank
statistics; their limits were 62.1319 and 62.1406 ms. Measured candidate step
trials were 71.7910, 71.7081 and 71.6894 ms.

Timing uses isolated DecodeBenchConnector with synthetic acceptance
`[0.6,0.6,0.6,0.6,0.6]`; it is separate from real-prefill HumanEval and does not
measure end-to-end prefill latency. The largest activity decrease is combine,
followed by dispatch. Expert GEMM activity increased slightly; projection and
attention activity were essentially unchanged. LPLB adds about 0.2472 ms of
mapping and 0.3329 ms of random-number-generation activity per step. These are
kernel activity statistics across streams, not additive wall-step savings or
a proof of network-only latency reduction. Balancing expert replicas can
change combine sender load and result-arrival waits; this run has not isolated
pure transfer time from waiting.

Performance and provenance records are
`run/dsv4.1/033/fp8_lplb_validation_20261204/{baseline_performance_summary.json,candidate_performance_summary.json,candidate_step_comparison.json,candidate_operator_comparison.json,kernel_activity_breakdown.json,frozen_harness_finalcheck.json}`.
Both source trees were clean throughout the frozen measurements. Adapter and
Core production code were not changed. The environment-only configuration entry was added after these measurements;
its CPU configuration/factory regression and actual-artifact equivalence
checks are reported separately. It uses the same artifact importer and GPU
router. No new full-model timing or HumanEval run is attributed to the entry
change; the evaluated production commit remains `2778cdaf`.
