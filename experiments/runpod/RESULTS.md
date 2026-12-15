# RunPod profiling campaign: results so far

Measured RL and inference performance on rented H100s, compared against the runtime model (`model.py`). Plan and
run definitions: [PLAN.md](PLAN.md), [runs.py](runs.py); how to run: [README.md](README.md).

**Stack:** NeMo-RL v0.8.0 (container `nvcr.io/nvidia/nemo-rl`), vLLM 0.29.0, Ray 2.58, torch 2.13 / CUDA 13.0,
H100 80GB SXM (driver 595.112).

**Common setup:** Qwen3 models. RL runs use async GRPO (generation and training on separate GPUs, one step
off-policy) on NeMo's default math data.

**Method:** every RL run is 12 steps; steps 1-2 are dropped as warm-up, so each figure is the median of 10 steady
steps. Model predictions were pre-registered before each run, then re-evaluated at the run's measured lengths
(mean, cv, prompt length), so a mismatch can't come from guessing response length.

**Reproduce:** every number here comes from `python experiments/runpod/analyse.py <decode | compare <id> | split | summary>`.

| session | hardware | what | status |
|---|---|---|---|
| A | 1-2x H100 | smoke tests, vLLM decode sweep (bf16 + FP8), overnight small-model RL runs | done; overnight RL runs failed (§A4) |
| B | 8x H100, one node | dense size sweep, generation/training split sweep, 16k long-context run | done |
| C | 4 nodes, 32x H100 | multi-node, MoE, weight sync across nodes | not started |

Model constants referred to below (`analyse.py`):

| constant | meaning | value |
|---|---|---|
| `MFU_TRAIN` | trainer efficiency (fraction of peak FLOPs) | 0.40 |
| `MFU_INF` | inference efficiency when compute-bound | 0.30 |
| `BW_EFF` | inference efficiency when memory-bandwidth-bound | 0.85 |

Ratios are **measured / model** throughout, for throughput or time as labelled.

---

## Headline findings

1. **On one node the model predicts RL step time within ±10% in 5 of 7 runs**, and names the right bottleneck stage
   (rollout vs update) in all 7. The two misses have identified causes: trainer parallelism (finding 2) and KV
   sizing at long lengths (finding 4).
2. **Trainer efficiency falls as the model is split across more GPUs:**

   | trainer layout | implied efficiency |
   |---|---|
   | whole model on each GPU, 1 GPU | 0.41 |
   | whole model on each GPU, 6 GPUs | 0.36 |
   | split 2 ways (tensor parallel 2) | 0.34 |
   | split 4 ways (tensor parallel 4) | 0.29 |

   The model assumes a flat 0.40. This is the first controlled measurement of the training-side gap that grows
   with sharding degree in the published-run calibration (32B, −72%).
3. **The generation/training split solver is validated:** the measured 4B split curve is reproduced within 0.92-1.03.
4. **Inference (decode) is modelled within roughly ±15-30% for dense models in every regime.** At long outputs, the
   model's two ways of sizing the KV cache bracket the measurements:
   - *peak:* every sequence slot sized for the longest response; gives a lower bound on throughput
   - *expected:* sized for the average in-flight footprint; gives an upper bound
5. **The MoE expert-read correction is confirmed.** Without it, the model overpredicts Qwen3-30B-A3B decode
   throughput 1.6-4.3x; with it, within 0.78-1.65x.
6. **FP8 buys little for dense models: 1.1-1.3x faster decode** (2-2.5x for the MoE; FP8 KV cache 1.4-1.6x at 16k).
   The model's assumed 2x FP8 compute speed-up is too high. For the countermeasures analysis: quantised rollouts are
   a modest lever, not an order of magnitude.
7. **RL nodes draw ~75-80% of rated power on average:** 450-560 W per H100 against 700 W rated, with p95 at
   700 W. That matters for the site-power detection thresholds.

---

## Session A: smoke tests, decode sweep, overnight runs

### A1. Smoke tests: e0a, e0b (Qwen2.5-1.5B, NeMo quickstart config)

These two runs check the stack and the measurement pipeline only; colocated runs aren't in the model.

| run | layout | wall | step | per-step stages |
|---|---|---|---|---|
| e0a | 1 GPU, colocated (generation and training share it) | 557 s | ~65 s | generation 5-6 s, log-probs 13 s, training 20 s, weight hand-over ~10 s |
| e0b | 2 GPUs, async 1 generation : 1 training | 376 s | ~36 s | log-probs + training ~30.5 s (binding); slowest trajectory 8-14 s; trainer waits 0.3 s; weight sync 0.06 s |

**What they validated:**
- **Lengths:** the per-sample length extraction exactly reproduces NeMo's logged mean response length.
- **Length cap:** our at-cap share (65%) matches NeMo's own truncation rate (0.62-0.68).
- **Throughput:** our tokens/s/GPU formula matches NeMo's (~3,440).
- **Async:** separating generation and training removes generation from the critical path (65 → 36 s per step).

### A2. vLLM decode sweep, bf16

`vllm bench throughput`: 512-token random prompts, fixed output length, n prompts. Model weights get 0.9 of GPU
memory (vLLM's default); the model is told the same. Table shows measured output tok/s, then measured / model under
peak and expected KV sizing.

**Dense models** (8B and 14B at TP1, 32B at TP2):

| config | 8B | 14B | 32B |
|---|---|---|---|
| 1k × 64 (memory-bound) | 5,748 · 0.92 | 3,720 · 0.96 | 3,186 · 0.88 |
| 1k × 256 (compute-bound) | 10,185 · 1.28 | 5,735 · 1.12 | 5,404 · 1.13 |
| 1k × 1024 | 9,041 · 1.14 | 5,639 · 1.10 | 5,124 · 1.07 |
| 4k × 64 | 4,206 · 0.93 | 2,797 · 1.30 / 0.87 | 2,787 · 0.85 |
| 4k × 256 | 4,853 · 0.97 / 0.92 | 3,172 · 1.11 / 0.87 | 3,260 · 1.00 / 0.86 |
| 4k × 1024 | 5,008 · 1.01 / 0.95 | 3,301 · 1.06 / 0.87 | 3,256 · 0.96 / 0.80 |
| 16k × 64 (KV-limited) | 1,522 · 1.07 / 0.94 | 1,020 · 1.30 / 0.98 | 1,060 · 1.17 / 0.80 |
| 16k × 256 | 1,635 · 1.15 / 0.94 | 1,095 · 1.31 / 0.93 | 1,132 · 1.20 / 0.85 |

Format: measured tok/s · ratio vs peak sizing / ratio vs expected sizing (one ratio where both sizings agree).

**MoE: Qwen3-30B-A3B, TP1**

| config | tok/s | vs peak | vs expected | without MoE fix |
|---|---|---|---|---|
| 1k × 64 | 2,701 | 1.03 | 1.03 | 0.23 |
| 1k × 256 | 3,816 | 1.14 | 1.14 | 0.29 |
| 1k × 1024 | 4,248 | 1.09 | 1.09 | 0.30 |
| 4k × 64 / 256 / 1024 | 1,834 / 2,105 / 2,107 | 1.58-1.65 | 1.20-1.26 | 0.39-0.40 |
| 16k × 64 / 256 | 860 / 871 | 1.39-1.40 | 1.16-1.18 | 0.63 |

**Interpretation:**
- **Wave and concurrency accounting holds** across memory-bound, compute-bound, multi-wave (up to 43 waves) and
  KV-capacity-limited regimes.
- **Implied efficiencies:**
  - compute-bound configs run 7-28% faster than modelled → inference efficiency ~0.32-0.38 (assumed 0.30)
  - single-wave memory-bound configs run 4-15% slower → bandwidth efficiency ~0.72-0.82 (assumed 0.85)
- **KV sizing:** at long outputs vLLM's paged cache sits between peak and expected sizing. Peak is closer for
  dense 8B/32B; the 30B-A3B MoE sits closer to expected.
- **MoE expert-read correction:** without it the model reads all experts' weights per token and overpredicts
  throughput 1.6-4.3x. With it the 1k configs are within 3-14%. The residual 4k/16k gap (1.2-1.65x) suggests the
  MoE KV or concurrency accounting is pessimistic.

### A3. FP8 decode (vLLM online FP8)

Two variants: `--quantization fp8` (weights and activations, per-tensor scales) and `--kv-cache-dtype fp8`, on the
same configs. Speed-up vs bf16, measured (model):

| config | 8B weights FP8 | 30B-A3B weights FP8 |
|---|---|---|
| 1k × 64 (memory-bound) | 1.28x (1.50x) | 1.46x (1.83x) |
| 1k × 256 (compute-bound) | 1.13x (1.41x) | 2.45x (3.59x) |
| 4k × 256 | 1.12x (1.20x) | 2.33x (3.3-3.6x) |
| 16k × 64 | 1.18x (1.16-1.22x) | 2.02x (2.3x) |
| **KV cache FP8**, 16k × 64 | 1.61x (1.79-1.99x) | 1.43x (1.41-1.48x) |

**Interpretation:**
- **Compute-bound:** dense FP8 gives ~1.13x where the model assumes 2x. vLLM's online FP8 GEMMs don't double
  throughput at these shapes; an FP8 compute multiplier of ~1.1-1.3 for vLLM fits better.
- **Memory-bound:** halving weight bytes yields ~1.3-1.5x, not 2x. Scale handling and the fixed per-step costs
  don't shrink.
- **The MoE gains more** (2-2.5x): its bf16 MoE kernels are less efficient, and the memory FP8 frees goes to more
  KV and concurrency. The model points the right way but overshoots.
- **FP8 KV cache:** the model gets this about right, because at 16k it simply doubles how many sequences fit.
- **For the evader-strategies analysis:** weight/KV quantisation speeds rollouts by ~1.1-2.5x. Useful to an evader,
  but not a regime change.
- **Caveat:** NeMo-RL's FP8 rollout uses block-scaled FP8 (a different kernel path); the RL test of it (o-b1k-fp8)
  failed on setup (§A4) and wasn't rerun.

### A4. Overnight RL runs on 2 GPUs (Qwen3-1.7B, quickstart config): failed, partial data

**What happened:**
- **Six of the seven runs ran out of memory in their first training step.** The quickstart config is tuned for
  512-token sequences (4 sequences per micro-batch, no activation checkpointing); at 4k-16k tokens the trainer
  peaked at 78 GB. No RL step completed.
- **FP8 rollout (o-b1k-fp8) failed at startup:** the FP8 kernels' cache folder (`~/.tensorrt_llm/tmp`) didn't exist.
- **Both are fixed in the scripts** (micro-batch 1 + checkpointing; folder created), but the runs weren't repeated:
  session B covers the questions that matter more.

**Salvaged: time to the first training step** (from 1 Hz GPU logs):

| run | rollouts per batch | batches generated concurrently | time to first training step | per batch |
|---|---|---|---|---|
| o-b256 | 256 | 2 | 143 s | ~72 s |
| o-b1k | 1,024 | 2 | 567 s | ~284 s |
| o-b4k | 4,096 | 2 | 2,249 s | ~1,125 s |
| o-age2 | 1,024 | 3 | 740 s | ~247 s |
| o-age4 | 1,024 | 5 | 1,400 s | ~280 s |
| o-long (16k) | 512 | 2 | 1,617 s | ~808 s |

**Interpretation (tentative):**
- **No fixed per-step overhead at ≥256 rollouts:** time is linear in batch size (~0.55 s per rollout, intercept ≈ 0).
- **Per-batch time matches the model.** NeMo's async collector starts the next batch(es) immediately, so the
  generator works on (age + 1) batches at once. Dividing by that gives ~250-285 s per 1,024 rollouts, against the
  model's 262 s (o-b256 72 vs 66 s; o-b4k 1,125 vs 1,045 s; o-long 808 vs 979 s).
- **Caveats:** response lengths weren't measured (no step finished), so this assumes E[R] ≈ 3,000, and assumes the
  collector shares throughput evenly between batches.

---

## Session B: one node, 8x H100 (Megatron trainer)

Configs are derived from NeMo's dense async performance recipe, scaled down to one node: 64 prompts × 32 samples
(2,048 rollouts per step), 4k length cap, vLLM TP1 per generation GPU. Larger configs use activation checkpointing
("ckpt") and log-prob micro-batch 1 to fit in memory.

### B1. Step time

| run | config | E[R] | binding stage | step (meas) | step (model) | ratio | rollout | update |
|---|---|---|---|---|---|---|---|---|
| d4b | 4B, 4 gen : 4 train, TP1 | 3,212 | rollout | 215 s | 217 s | 0.99 | 0.99 | 1.07 |
| d8b | 8B, 4:4, TP2 | 3,233 | update | 307 s | 285 s | 1.08 | 0.91* | 1.17 |
| d14b | 14B, 4:4, TP4, ckpt | 3,156 | update | 831 s | 590 s | **1.41** | 0.79* | **1.40** |
| s4b-g2 | 4B, 2:6 | 3,204 | rollout | 373 s | 403 s | 0.92 | 0.92 | 1.10 |
| s4b-g6 | 4B, 6:2 | 3,204 | update | 293 s | 284 s | 1.03 | 1.04* | 1.02 |
| s4b-g7 | 4B, 7:1, ckpt | 3,206 | update | 691 s | 711 s | 0.97 | 1.00* | 0.97 |
| l8b | 8B, 16k cap, ckpt | 7,190 | rollout | 405 s | 545 s | **0.74** | 0.74 | 0.93 |

\* Update-bound run: the rollout figure is the slowest trajectory per batch, a lower bound when a batch needs
several generation waves.

### B2. Split sweep (4B, 8 GPUs)

| generation : training GPUs | 2:6 | 4:4 | 5:3 | 6:2 | 7:1 |
|---|---|---|---|---|---|
| measured | 373 s | 215 s | not run | 293 s | 691 s |
| model | 403 s | 217 s | 190 s (predicted optimum) | 284 s | 711 s |

The model tracks the whole curve (0.92-1.03) and gets the regime change right: rollout-bound below 5 generation
GPUs, update-bound above. Its predicted optimum (5:3) is untested.

### B3. Trainer efficiency by parallel layout

Implied efficiency from `compare`, covering the log-prob and training passes:

| layout | run | log-prob pass | training pass | implied efficiency |
|---|---|---|---|---|
| TP1, 1 GPU (ckpt) | s4b-g7 | 148 s | 542 s | 0.41 |
| TP1, 2 GPUs | s4b-g6 | 71 s | 218 s | 0.39 |
| TP1, 4 GPUs | d4b | 37 s | 115 s | 0.37 |
| TP1, 6 GPUs | s4b-g2 | 25 s | 73 s | 0.36 |
| TP2, 4 GPUs (8B) | d8b | 63 s | 241 s | 0.34 |
| TP4, 4 GPUs (14B, ckpt) | d14b | 193 s | 635 s | 0.29 |

- **Data parallelism costs a little:** efficiency drops ~3% per doubling of data-parallel width.
- **Tensor parallelism costs much more.** At TP4 both passes slow down: d14b's log-prob pass runs at ~0.26
  against ~0.37-0.44 for the 4B and 8B runs.
- **Log-prob micro-batch 1 isn't the cause:** s4b-g6 uses it too and still reaches 0.39.
- **Leading suspect:** the resolved config overlaps data-parallel gradient traffic with compute, but sets no
  tensor-parallel overlap, so tensor-parallel communication sits on the critical path and grows with TP degree.
- **Confound:** TP degree, model size and checkpointing change together across the three dense runs.
- **Next:** a kernel-level profile to separate the causes (proposed; see "Next" below).

### B4. Rollout and KV sizing at long lengths

| run | rollout meas | model, peak sizing | model, expected sizing |
|---|---|---|---|
| d4b | 215 s | 217 s (0.99) | 209 s (1.03) |
| s4b-g2 | 372 s | 403 s (0.92) | 391 s (0.95) |
| d8b | 259 s* | 285 s (0.91) | 249 s (1.04) |
| d14b | 383 s* | 487 s (0.79) | 332 s (1.15) |
| l8b (16k, cv 0.77) | 405 s | 545 s (0.74) | 354 s (1.14) |

- **Same bracketing as the decode sweep:** the RL rollouts sit between the two KV sizings.
- **The gap grows with length variance:** peak sizing charges every slot for the longest response, which hurts most
  when lengths vary widely (l8b: cv 0.77).

### B5. Other measurements

- **Weight sync (trainer → generators) is negligible on one node:** 0.2-1.1 s per step against 0.0-0.1 s
  modelled, i.e. 15-78 GB/s effective vs 400 GB/s assumed. It's a fixed overhead, not bandwidth-limited, and under
  0.5% of any step. It only matters across WAN, where the model uses WAN bandwidth.
- **Lengths** (Qwen3 thinking, math):
  - 4k cap: E[R] ≈ 3.2k for 4B/8B/14B alike, with ~60% of samples cut off at the cap, so E[R] is a lower bound.
  - 16k cap: mean 7,190, median 5,477, cv 0.77, 15% cut off; the longest response per step averages 2.3x the
    step's mean.
- **Power (mean per GPU):**
  - balanced layouts: 450-560 W
  - one side idling: 280-360 W (s4b-g7, s4b-g2)
  - p95 is ~700 W throughout

---

## What this means for the model and the paper

| item | current model | measured | proposed change |
|---|---|---|---|
| trainer efficiency | flat 0.40 | 0.36-0.41 (TP1), 0.34 (TP2), 0.29 (TP4) | efficiency as a falling function of TP degree, weakly of DP; profile first to separate causes |
| inference efficiency, compute-bound | 0.30 | ~0.32-0.38 | ~0.35 |
| inference efficiency, memory-bound | 0.85 | ~0.72-0.82 single-wave | ~0.78 |
| FP8 compute multiplier (vLLM) | 2.0 | ~1.1-1.3 dense | ~1.2; keep a separate FP8 KV option |
| KV sizing (paged engines) | peak | between peak and expected | interpolate, or use expected plus a margin |
| MoE expert reads | expert-touch fix | confirmed at 1k; ~1.2-1.6x pessimistic at 4k-16k | keep; look at MoE KV/concurrency at long outputs |
| weight sync on one node | bandwidth-only | ~0.2-1 s fixed overhead | optional fixed latency term |
| average power | 700 W per GPU | ~0.75-0.8 of TDP | use ~0.8 x TDP for site power |

**For the feasibility and countermeasures sections:**
- **Rollout-side modelling is trustworthy on one node** (within ~10% at 4k, bracketed at 16k).
- **The main remaining uncertainty is the trainer's parallelism penalty.** It grows with sharding degree, which is
  exactly the regime large covert runs live in.
- **FP8 quantisation is a modest evader lever** (≤1.3x dense, ≤2.5x MoE). HBM capacity and bandwidth stay the binding
  inference resources.
- **Power-based detection should assume ~80% of rated GPU power** for RL workloads, not 100%.

## Caveats

- **Single node only.** Inter-node data parallelism, pipeline parallelism, MoE expert parallelism and inter-node
  weight sync are untested until session C.
- **Capped lengths:** the 4k runs' lengths are dominated by the cap (60% cut off). Step-time accuracy is
  unaffected, since the model is evaluated at the measured lengths, but the length distribution is unrealistic.
- **d14b changes three things relative to d8b:** TP degree, model size and checkpointing.
- **Decode figures are vLLM `bench throughput` with random prompts.** Real RL prompts and stop conditions differ;
  the RL runs (B4) are the in-loop check.
- **The session A overnight RL data is indirect:** no step finished, and the lengths are assumed.

## Next

- **Kernel-level profile** of training steps at TP1/TP2/TP4 on the same model (4B), plus 14B at TP2 x PP2, and
  GEMM / all-reduce microbenchmarks: attributes the efficiency drop to GEMM shape, exposed communication or idle
  time.
- **s4b-g5:** tests the predicted optimal split.
- **Session C (4-node cluster):** multi-node, MoE (Qwen3-30B-A3B), and the published NeMo anchor (m30-4n: 111 s per
  step).
- **Fold the proposed changes into `model.py`,** then re-run `analyse.py summary` to check nothing regresses.
