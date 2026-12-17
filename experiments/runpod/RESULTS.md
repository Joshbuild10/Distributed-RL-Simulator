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

**Reproduce:** every number here comes from `python experiments/runpod/analyse.py <decode | compare <id> | split |
latency | stages | moebench | moewidth | summary>`.

| session | hardware | what | status |
|---|---|---|---|
| A | 1-2x H100 | smoke tests, vLLM decode sweep (bf16 + FP8), overnight small-model RL runs | done; overnight RL runs failed (§A4) |
| B | 8x H100, one node | dense size sweep, generation/training split sweep, 16k long-context run | done |
| C | 4 nodes, 32x H100 | multi-node dense + MoE RL, small-batch decode latency to TP8 | done (2026-12-17) |
| MoE bench | 1x H100 | MoE vs dense layer efficiency, host-overhead tests, CUDA graphs, model width (§C4-C5) | done (2026-12-17) |
| K | 2x H100 | rollout staleness (pipelining), in-loop FP8 rollout, speculative decoding, natural-length KV | running (started 2026-12-17) |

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
   700 W. That matters for the site-power detection thresholds. (Multi-node runs drew less: 360-400 W, §C1.)
8. **Single-sequence decode = weight reads at 82% of peak bandwidth + ~16 µs per tensor-parallel all-reduce.**
   Three numbers fit all seven batch-1 points (8B-72B, TP1-TP8) within ~5%, and predict NVIDIA's independent
   405B FP8 measurement (8x H200) at 53 vs 56 tok/s. Carried to the paper's 405B at TP16, decode runs at ~0.76 of
   the model's speed (0.65 if cross-node all-reduces cost twice as much): the paper's "decode bandwidth x0.75"
   sensitivity is the measured case, not a pessimistic one. FP8 at that point: ~1.5x, not 2x (§C2).
9. **NeMo's MoE recipe reproduces (115 vs 111 s published) and is trainer-bound, not rollout-bound.** The MoE
   trainer runs at an implied 0.13 MFU on active parameters against the model's 0.40, so the model calls it
   rollout-bound at 96 s. When the rollout does bind (`m30-3n`), the MoE decode model is within 11%. The paper's MoE
   validation residual is the trainer, not decode (§C1).
11. **The MoE trainer loss is a narrow-layer effect.** It is fixed host overhead (~3-8 ms per layer per
   micro-batch) that Qwen3-30B-A3B's small layers cannot hide. At Qwen3-235B-A22B and DeepSeek-V3 width the same
   4k micro-batch is GPU-bound: 0.48-0.53 training efficiency, 0.84-0.90 of dense, and CUDA graphs gain nothing
   (§C4-C5). The 0.13 should not be carried to the paper's large MoE models.
10. **Multi-node dense runs match:** 8B on 2 nodes 1.01x, 32B on 4 nodes 1.10x; 1 -> 2 node scaling is linear.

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
- **MoE expert-read correction:** without it the model reads only one token's active experts per decode step and overpredicts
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

## Session C: 4 nodes, 32x H100 (2026-12-17)

RunPod Instant Cluster, InfiniBand between nodes (`NET/IB` confirmed). 8 steps per run, steps 1-2 dropped (6 steady
steps; 4 for `m30-4n-tcp`). Setup failures and fixes (volume full, NCCL CollNet mismatch, checkpoint-conversion
race, DeepEP compile) are fixed in the scripts (`pod/ray_cluster.sh`, `pod/bootstrap.sh`, `pod/cluster_night.sh`). 4k cap, so ~60% of samples hit the cap as in session B.

### C1. RL step time

| run | config | trainer layout | binding | step meas | model | ratio | update meas / model | implied trainer MFU |
|---|---|---|---|---|---|---|---|---|
| `d8b-2n` | 8B, 2 nodes, 8 gen : 8 train | TP2 x DP4 | update | 155 s | 154 s | **1.01** | 152 / 131 s | 0.35 |
| `d32b-4n` | 32B, 4 nodes, 16 : 16 (NeMo recipe at half size) | TP4 x PP4 | update | 317 s | 288 s | **1.10** | 313 / 288 s | 0.37 |
| `m30-4n` | 30B-A3B MoE, NeMo's exact recipe, 16 : 16 | EP8 x PP2 | update | 115 s | 96 s | 1.20 | 109 / 35 s | **0.13** |
| `m30-3n` | same trainer, half the generation pool (8 : 16) | EP8 x PP2 | rollout | 212 s | 191 s (158 s*) | 1.11 (1.35*) | 109 / 35 s | 0.13 |
| `m30-4n-tcp` | `m30-4n` with `NCCL_IB_DISABLE=1` | EP8 x PP2 | update | 112 s | 92 s | 1.21 | 108 / 33 s | 0.12 |

\* Pre-registered value. The model rounds to whole generation waves, and the measured prompt length (105 vs 115
tokens assumed) frees one KV slot too few, so it flips from 3 to 4 waves. The truth (continuous batching) lies
between; the integer-wave step is a model artefact worth smoothing.

- **NeMo's published MoE number reproduces:** 115 s vs 111 s (1.04x), 1,867 vs 1,917 tok/s/GPU.
- **The MoE run is trainer-bound.** Generation waits only 2.5 s per step; training plus log-probs take 109 s
  against the model's 35 s. Implied trainer MFU on active parameters: 0.13 (the model assumes 0.40; the earlier
  review proposed 0.20 from DeepSeek-V3 pre-training). Small-active MoE training (3B active, EP8, `hybridep`
  dispatch) pays expert-dispatch and load-balancing costs the dense FLOP count doesn't see.
- **MoE decode holds up in the loop.** With the rollout binding (`m30-3n`), measured/model is 1.11 with the
  expert-touch read (1.35 against the pre-registered 3-wave value). Without the fix the model would predict 77 s
  (2.8x too fast).
- **Inter-node bandwidth doesn't matter for these layouts.** Turning InfiniBand off changed nothing (112 vs 115 s).
  The MoE trainer is EP8 inside a node and PP2 across nodes, with no data-parallel gradient all-reduce, so little
  crosses nodes. Caveat: the run logged no NCCL transport line, so it isn't confirmed that the weight sync really
  fell back to TCP (it still moved 61 GB in 0.6 s, ~107 GB/s, faster than plausible for TCP).
- **Dense multi-node is accurate.** `d8b-2n` 1.01x; 1 -> 2 nodes gives 307 -> 155 s, linear (model 285 -> 154).
  `d32b-4n` 1.10x at MFU 0.37.
- **The TP penalty is not just TP degree:** `d32b-4n` trains at TP4 x PP4 with MFU 0.37, against 0.29 for `d14b`
  at TP4 on one node (which also had checkpointing and log-prob micro-batch 1). Larger per-GPU matrices hide
  TP communication better; `d14b` may be the outlier.
- **Weight sync across nodes:** 61-66 GB in 0.5-0.7 s (~100-130 GB/s effective vs 400 GB/s assumed); under 1% of
  any step.
- **Power:** 360-400 W mean per GPU (52-57% of TDP), p95 ~690 W, lower than the single-node runs (450-560 W):
  the update-bound runs leave generation GPUs partly idle.

### C2. Small-batch decode latency (node 2, vLLM offline, `latency.py` fixed mode)

Time per output token from the difference between 128- and 1,024-token forced outputs (prefill cancels), 512-token
random prompts, greedy. Batch 1-8 differ by <5% (weight-read bound), so batch 1 is shown.

| model | TP | GB/GPU (bf16) | bf16 ms/token | meas/model | FP8 ms/token | FP8 speed-up |
|---|---|---|---|---|---|---|
| Qwen3-8B | 1 | 16.4 | 6.77 | 1.26 | 4.58 | 1.48x |
| Qwen3-8B | 2 | 8.2 | 4.35 | 1.62 | 3.39 | 1.28x |
| Qwen3-8B | 4 | 4.1 | 3.03 | 2.26 | - | - |
| Qwen3-32B | 4 | 16.4 | 8.50 | 1.51 | 6.32 | 1.34x |
| Qwen3-32B | 8 | 8.2 | 5.78 | 2.05 | 4.93 | 1.17x |
| Qwen2.5-72B | 4 | 36.4 | 16.11 | 1.28 | 10.63 | 1.52x |
| Qwen2.5-72B | 8 | 18.2 | 9.99 | 1.59 | 7.58 | 1.32x |

**Fit** (least squares, bf16, 7 points, all within ~5%):
`ms/token = 0.363 x (weight GB per GPU) + 0.0158 x (2 all-reduces x layers, if TP > 1) + 0.58`
- **Bandwidth term:** 2.76 TB/s = **0.82 of H100 peak**. The model's `bw_eff` 0.85 is right.
- **Communication term:** ~16 µs per all-reduce, two per layer. The model has no such term, which is why the
  error grows with TP and with layer count per GPU-byte: at TP8 on 8 GB/GPU it doubles the time.
- **Fixed:** 0.6 ms per token (1.1 ms for FP8: activation quantisation).
- FP8 fit: 0.391 ms/GB (0.76 of peak), the same 16 µs per all-reduce.

**Check against an independent measurement:** the FP8 fit, scaled to H200 bandwidth, gives 405B at TP8 53 tok/s;
NVIDIA measured 56 tok/s.

**Carried to the paper's headline (405B, TP16, H100):**

| | ms/token | vs model (17.8 ms) |
|---|---|---|
| bf16, all-reduce at the measured intra-node 16 µs | 22.9 | 0.78 |
| bf16, cross-node all-reduce 2x slower | 26.9 | 0.66 |
| bf16, 3x slower | 30.9 | 0.58 |
| FP8, intra-node all-reduce | 15.1 | 1.52x faster than bf16 |

The 16-GPU node spans two servers, so the cross-node rows are the realistic range (TP16 across nodes was not
measured). The ceiling scales with this term: the paper's sensitivity runs (decode x0.75 -> 2.20e26; 0.7 ->
2.05e26) cover the measured case.

Not run on the cluster: speculative decoding and the natural-length configs (they are in the 2-GPU `night_k`
queue).

### C3. Every stage of every run (`analyse.py stages`)

Measured / model, seconds. The model's update is split as it counts it: the log-prob pass is one forward-equivalent
of 4 (5 with checkpointing), training the rest. Rollout in update-bound runs is the slowest trajectory capped at the
step (one batch's generation time); NeMo's generation tok/s is per step wall time, so it can't stand in.

| run | bound | step | rollout | log-prob pass | training | trainer layout |
|---|---|---|---|---|---|---|
| d4b | rollout | 0.99 | 0.99 | 1.04 | 1.08 | TP1 |
| d8b | update | 1.08 | 0.91 | 0.98 | 1.24 | TP2 |
| d14b | update | 1.41 | 0.79 | **1.64** | 1.35 | TP4, ckpt |
| s4b-g2 | rollout | 0.92 | 0.92 | 1.14 | 1.09 | TP1 |
| s4b-g6 | update | 1.03 | 1.04 | 1.00 | 1.02 | TP1 |
| s4b-g7 | update | 0.97 | 1.00 | 1.04 | 0.95 | TP1, ckpt |
| l8b | rollout | 0.74 | 0.74 | 0.99 | 0.91 | TP2, ckpt |
| d8b-2n | update | 1.01 | 0.94 | 1.05 | 1.19 | TP2 |
| d32b-4n | update | 1.10 | **1.39** | 0.99 | 1.12 | TP4 x PP4 |
| m30-4n | update | 1.20 | ≤1.20 | **2.50** | **3.36** | EP8 x PP2 |
| m30-3n | rollout | 1.11 | 1.11 | **2.57** | **3.34** | EP8 x PP2 |
| m30-4n-tcp | update | 1.21 | ≤1.21 | **2.72** | **3.40** | EP8 x PP2 |

Refit is 0.2-1.1 s measured vs 0.0-0.2 s modelled everywhere: a fixed cost, under 1% of every step.

- **Dense forward passes are modelled almost exactly:** log-prob 0.98-1.05 in 9 of 10 dense runs, at TP1, TP2 and
  TP4 x PP4.
- **The dense TP penalty is in training, not the forward pass:** TP2 runs 1.19-1.24 on training but 0.98-1.05 on
  log-probs. It sits in the backward pass, gradient handling or optimizer.
- **d14b is an outlier, not the TP4 trend:** its forward pass alone is 1.64x, while `d32b-4n` at TP4 x PP4 is 0.99.
  The likely cause is memory pressure: the tightest trainer fit (log-prob micro-batch 1, expandable segments),
  not TP degree.
- **Hidden rollouts are mostly right too:** 0.79-1.04 for dense runs. The exception is `d32b-4n` (1.39), whose
  vLLM engines run at TP4 in the compute-bound regime, consistent with §C2's per-all-reduce cost. The stage is
  hidden behind training, so the step is unaffected.
- **MoE loses efficiency in both trainer passes:** 2.5-2.7x on the forward-only log-prob pass and 3.4x on training.

### C4. Where MoE training loses efficiency (1x H100, `pod/moe_layer_bench.py`, `analyse.py moebench`)

Four Qwen3-30B-A3B layers at full width (Megatron-Core 0.20 + Transformer Engine 2.18 from NeMo-RL's Megatron worker
venv, random weights), against a dense stack with the same FLOPs per token (MLP width 8 x 768). `moe16` is one
rank's slice of the EP8 trainer: 16 local experts, ~T/2 tokens each, no communication. Efficiency = fraction of
bf16 peak, layer FLOPs only.

| config | tokens per micro-batch | tokens per expert | forward | fwd+bwd | GPU busy (fwd) |
|---|---|---|---|---|---|
| dense | 4k / 16k / 32k | - | 0.37 / 0.53 / 0.54 | 0.48 / 0.50 / 0.50 | 53% / 96% / 97% |
| moe16 (one EP8 rank) | 4k / 16k | 2,048 / 8,192 | **0.16** / 0.40 | **0.20** / 0.40 | **34%** / 96% |
| moe (all 128 experts) | 4k / 16k / 32k | 256 / 1,024 / 2,048 | 0.09 / 0.32 / 0.38 | 0.10 / 0.32 / 0.38 | 31% / 96% / ~100% |

NeMo's recipe packs sequences into **4,096-token micro-batches for training and 8,192 for log-probs**, so `moe16`
at 4k is the operating point.

- **At NeMo's micro-batch the MoE layer is host-bound.** The GPU is busy a third of the forward time. The expert
  module takes 4.5 ms forward and the rest of the MoE block (permute, dispatch, combine) 4.6 ms, against 2.3 ms for
  the whole dense MLP. Cause tested below: CPU time in Python/framework code, not syncs or launches.
- **This reproduces the Session C forward pass:** 0.16 here vs ~0.16 for NeMo's log-prob pass (at 8k tokens, where
  the bench gives ~0.2-0.25). Training is 0.20 here vs 0.12 in Session C. The rest (~1.5x) is what the bench leaves
  out: the EP8 all-to-all, pipeline parallelism, the fp64 router, the LM head and the optimizer.
- **It is a micro-batch effect, not a cost of MoE as such.** At 16k tokens per micro-batch the same slice reaches
  0.40, 0.75-0.8x of dense. The remaining gap is permute/sort/index kernels (~20% of kernel time) and expert GEMMs
  running at 0.56 vs 0.64 for the dense MLP.
- **Expert count matters only at small token counts:** 128 local experts at 4k tokens drop to 0.09 (256 tokens per
  expert, 128 GEMM pieces); at 32k tokens the two layouts converge (0.38 vs 0.40).
- **For the paper:** MoE trainer efficiency is a configuration property. NeMo's published recipe runs at ~0.13;
  the same hardware reaches ~0.40 on one rank with 4x larger micro-batches (memory permitting) or, presumably, CUDA
  graphs over the MoE layers (off in the recipe). A range of 0.13-0.40 fits the evidence better than a point value.

**Testing the CPU-bound hypothesis** (second run: CPU-side profile, token-count sweep, sync-free variant; tables
from `analyse.py moebench`):

| test | result | reading |
|---|---|---|
| Token-count floor: `moe16`, 512 -> 4,096 tokens | forward 15.4 / 15.3 / 15.4 / 14.8 ms, fwd+bwd 34-37 ms: **flat** | all the time is a fixed cost per micro-batch: ~3.9 ms per MoE layer forward, ~8.7 ms fwd+bwd. Dense: ~1.2 ms forward, plus real per-token work |
| Where the CPU blocks | host waits on the GPU for ~1% of the time at 4k (0.2 of 19 ms) | **not sync-bound:** the GPU waits for the CPU, never the reverse. At 16k the host waits 18-24% of the time: GPU-bound |
| Launch calls | 280 launches per forward (70/layer, vs 18 dense), 1.4 ms in launch calls | **not launch-API-bound:** 7% of the time |
| Sync-free routing (capacity 1.0, padded) | 4k: 14.8 -> 13.8 ms forward, 34.2 -> 32.0 ms fwd+bwd (-7%); 16k: efficiency 0.39 -> 0.45 forward | removing the device-to-host sync barely helps at 4k; at 16k it cuts the permute kernels (22% -> 10% of kernel time) |

- **So the cost is host-side Python/framework work:** Megatron's MoE router, token permutation and dispatcher
  bookkeeping, Transformer Engine's grouped-linear wrappers and PyTorch op dispatch. About 4 ms of CPU per MoE layer
  forward, against ~1 ms of GPU work at 4k tokens. GPU work only overtakes it at ~10k tokens (forward) or ~8k
  (fwd+bwd).
- **Intervention: CUDA graphs** (the same block replayed as a graph, capacity-padded routing for static shapes;
  `_gfwd` / `_gtrain` runs, eager and graph timed in the same process):

  | config | pass | eager | graph | speed-up |
  |---|---|---|---|---|
  | moe16, 4k tokens | forward | 0.18 | **0.44** | 2.41x |
  | moe16, 4k tokens | fwd+bwd | 0.23 | **0.40** | 1.74x |
  | moe16, 16k tokens | forward / fwd+bwd | 0.45 / 0.44 | 0.46 / 0.44 | 1.01x |
  | dense, 4k tokens | forward / fwd+bwd | 0.33 / 0.47 | 0.56 / 0.48 | 1.69x / 1.02x |

  Removing the host work lifts MoE at NeMo's 4k micro-batch to its 16k efficiency (0.44 vs 0.45 forward, 0.40 vs
  0.44 fwd+bwd), and changes nothing where the GPU was already the bottleneck (16k). **The host-overhead
  explanation is confirmed.** At 4k the MoE slice runs at 0.8x dense once graphed (forward 0.44 vs 0.56,
  fwd+bwd 0.40 vs 0.48).
- **Consequences:**
  - CUDA graphs are the matching fix. They need static shapes; capacity-padded routing provides them at no cost
    here (it was 7% faster eager).
  - Larger micro-batches also hide it, but **do not fit NeMo's layout:** measured activations of 92-126 kB per token
    per layer give ~56-63 GB per trainer GPU at 4k tokens, ~74-88 GB at 8k and ~110-138 GB at 16k (rough: ~38 GB
    static estimated from the layout; 24 layers per stage; two micro-batches in flight). 16k would need activation
    recompute or a deeper pipeline. This is likely why NeMo trains at 4k.
  - Host-bound code depends on CPU speed and contention. A real node runs 8 trainer processes plus Ray and NeMo
    workers on shared cores, which may add to the remaining ~1.5x between this bench and Session C.
- **For the paper:** MoE trainer efficiency is set by software overhead, not hardware: ~0.13 as NeMo ships it.
  ~0.40-0.44 on one GPU slice once the host overhead is removed, shown directly with CUDA graphs and padded routing
  at NeMo's own micro-batch size (no extra memory). The 0.13-0.40 range stands; an evader with engineering effort
  sits at the top of it. Still unmeasured: what the EP8 all-to-all and pipeline add on top (the ~1.5x between this
  bench and Session C).

Caveats: GPU-busy above 100% at large batches means overlapping kernels (multi-stream grouped GEMM), so it is only
a rough idle indicator. Module times are forward only. Random routers spread tokens evenly; trained routers are less
balanced, which would make the real case worse, not better. The cross-GPU dispatch was not measured (one GPU).
Host-bound timings vary run to run (dense at 4k: 6.6 vs 12.1 ms forward between the two runs); the 16k (GPU-bound)
figures repeat within ~3%. The CPU profile inflates wall time; the blocked and launch shares are what matter.

### C5. MoE efficiency vs model width (1x H100, `pod/moe_width.sh`, `analyse.py moewidth`)

Question: is the host-bound loss in C4 (~3-4 ms of CPU per MoE layer per micro-batch, fixed) specific to
Qwen3-30B-A3B's narrow layers, or does it carry to the paper's large MoE models? One expert-parallel rank's layer
slice (16 local experts, top-8, ~T/2 tokens per expert) of each model, 4 layers, all on the same pod:

| | hidden | experts (width) | attention |
|---|---|---|---|
| Qwen3-30B-A3B | 2048 | 128 (768) | GQA 32 q / 4 kv |
| Qwen3-235B-A22B | 4096 | 128 (1536) | GQA 64 q / 4 kv |
| DeepSeek-V3 | 7168 | 256 (2048) + 1 shared (2048) | MLA approximated by GQA 128 q / 8 kv |

Efficiency (fraction of bf16 peak, layer FLOPs), forward / fwd+bwd:

| model | MoE 4k eager | MoE 4k graphed | MoE 16k | dense 4k | dense 16k | MoE / dense at 4k, eager |
|---|---|---|---|---|---|---|
| Qwen3-30B-A3B | 0.16 / 0.21 | 0.43 / 0.40 | 0.46 / 0.44 | 0.37 / 0.47 | 0.55 / 0.51 | 0.43 / 0.45 |
| Qwen3-235B-A22B | **0.50 / 0.48** | 0.54 / 0.51 | 0.55 / 0.53 | 0.62 / 0.57 | 0.61 / 0.57 | **0.80 / 0.84** |
| DeepSeek-V3 | **0.55 / 0.53** | 0.59 / 0.55 | 0.59 / 0.58 | 0.63 / 0.59 | 0.62 / 0.61 | **0.88 / 0.90** |

- **The host-bound loss is a narrow-layer effect.** At NeMo's 4k-token micro-batch, eager and dropless, the 235B
  and DeepSeek-V3 slices run at 0.48-0.53 in training, 0.84-0.90 of their dense controls, and within ~5% of their
  own 16k (GPU-bound) figures. CUDA graphs save 0.06-0.16 ms per layer there (1.00-1.02x), against 1.9 ms
  (forward) and 3.2 ms (fwd+bwd) per layer at 30B width. The GPU is saturated (busy >100%, i.e. overlapping
  streams) from 235B up, against 41% at 30B.
- **Mechanism, quantified:** per layer per 4k micro-batch, the 30B slice's host cost is ~3.3 ms forward / ~7.8 ms
  fwd+bwd (its eager time). GPU work per layer (graphed time) is 1.4 / 4.6 ms at 30B, 4.0 / 12.4 ms at 235B and
  10.0 / 32 ms at DeepSeek-V3. `t_layer ~ max(t_gpu, t_host)` reproduces the 30B eager figures (predicted 0.18 /
  0.23 vs measured 0.16 / 0.21). The margin over the host floor is 1.2x / 1.6x at 235B and 3x / 4x at DeepSeek-V3.
- **The 235B is near the edge.** If NeMo's real per-layer host cost is higher than this bench's (the 30B trainer
  ran at 0.13 in Session C vs 0.21 here, a ~1.6x gap of unknown split between host cost and EP communication), its
  forward/log-prob pass would turn host-bound and training would sit at the boundary: plausibly 0.7-1.0 of its
  GPU-bound efficiency. DeepSeek-V3 keeps a 2-3x margin either way.
- **Graph correctness check (new; closes the C4 caveat):** graphed forward outputs equal eager exactly (relative
  error 0; capture does not execute kernels, so the output buffer was filled by the replay); graphed gradients
  match eager to 2-4e-3 at 30B and 235B (bf16, non-deterministic backward reductions) and ~0 at DeepSeek-V3.
  The C4 graph speed-ups are real.
- **Reproducibility:** the 30B MoE figures repeat C4 on a different pod (eager 0.16 / 0.21 vs 0.18 / 0.23; graphed
  0.43 / 0.40 vs 0.44 / 0.40). The 30B dense 4k forward does not (0.37 here, 0.20-0.33 before): it is itself
  host-bound and depends on the pod's CPU.
- **For the paper:** MoE trainer efficiency depends on GPU work per layer per micro-batch, not on MoE as such.
  0.13 applies to small-active-width MoE as NeMo ships it; for the 235B / DeepSeek-V3 class, the layer runs at
  ~0.85-0.9 of dense, so a flat 0.40 is as defensible for them as for dense models (before EP all-to-all, which this
  bench does not include). A blanket MoE haircut would be wrong for the large models.

Caveats: one GPU, no cross-GPU dispatch (DeepSeek-V3 at EP16+ sends its all-to-all across nodes); random routers
(balanced); DeepSeek-V3's MLA is approximated, and its extra small ops (latent projections, decoupled RoPE) would add
host work, though against 10 ms of GPU work per layer. The activation-memory estimate is unreliable at large widths
(85-92 kB per token per layer at all three widths: the peak is taken net of all weight gradients, which are not all
live at the peak), so C4's memory figures are not extended here.

---

## What this means for the model and the paper

| item | current model | measured | proposed change |
|---|---|---|---|
| trainer efficiency, dense | flat 0.40 | 0.36-0.41 (TP1), 0.34-0.35 (TP2, 1-2 nodes), 0.29 (TP4, 14B) but 0.37 (TP4 x PP4, 32B) | not a simple function of TP degree; leave at 0.40 (deliberately optimistic) |
| trainer efficiency, MoE | 0.40 | 0.13 (Qwen3-30B-A3B, NeMo recipe, 4k-token micro-batches); ~0.40 on one rank at 16k (§C4). At 235B / DeepSeek-V3 width the layer is GPU-bound at 4k: 0.84-0.90 of dense (§C5) | width-dependent, not a blanket MoE haircut: 0.13 for narrow MoE as shipped, ~dense for 235B+; optionally a host floor `t_layer = max(t_gpu, n_micro x ~8 ms)` per layer |
| small-batch decode | weights / (0.85 x peak bw) | 0.82 x peak bw + ~16 µs per TP all-reduce + 0.6 ms | add a per-layer all-reduce latency term; at 405B TP16 it costs 22-42% |
| decode wave count | integer waves | continuous batching | smooth the ceil (m30-3n flips 158 -> 191 s on one KV slot) |
| inference efficiency, compute-bound | 0.30 | ~0.32-0.38 | ~0.35 |
| inference efficiency, memory-bound | 0.85 | ~0.72-0.82 single-wave | ~0.78 |
| FP8 compute multiplier (vLLM) | 2.0 | ~1.1-1.3 dense | ~1.2; keep a separate FP8 KV option |
| KV sizing (paged engines) | peak | between peak and expected | interpolate, or use expected plus a margin |
| MoE expert reads | expert-touch fix | confirmed at 1k; ~1.2-1.6x pessimistic at 4k-16k | keep; look at MoE KV/concurrency at long outputs |
| weight sync on one node | bandwidth-only | ~0.2-1 s fixed overhead | optional fixed latency term |
| average power | 700 W per GPU | ~0.75-0.8 of TDP | use ~0.8 x TDP for site power |

**For the feasibility and countermeasures sections:**
- **Rollout-side modelling is trustworthy on one node** (within ~10% at 4k, bracketed at 16k), and across nodes
  for dense and MoE (1.01-1.11x).
- **The ceiling's decode term is now measured:** ~0.66-0.78 of the model at 405B TP16, i.e. the paper's x0.75 /
  0.7 sensitivity rows (2.05-2.20e26) are the expected case.
- **The trainer's parallelism penalty is smaller than session B suggested** at large model sizes (0.37 at TP4 x
  PP4 for 32B); MoE training efficiency (0.13) is the large trainer-side gap for narrow MoE only. Large MoE
  layers (235B, DeepSeek-V3) run at ~0.85-0.9 of dense (§C5).
- **FP8 quantisation is a modest evader lever** (≤1.3x dense, ≤2.5x MoE). HBM capacity and bandwidth stay the binding
  inference resources.
- **Power-based detection should assume ~80% of rated GPU power** for RL workloads, not 100%.

## Caveats

- **Multi-node coverage is one cluster, 2-4 nodes, InfiniBand.** TP16 decode across nodes was not measured; the
  cross-node all-reduce cost in §C2 is a range, not a measurement. Session C runs have 6 steady steps (4 for the TCP run).
- **Capped lengths:** the 4k runs' lengths are dominated by the cap (60% cut off). Step-time accuracy is
  unaffected, since the model is evaluated at the measured lengths, but the length distribution is unrealistic.
- **d14b changes three things relative to d8b:** TP degree, model size and checkpointing.
- **Decode figures are vLLM `bench throughput` with random prompts.** Real RL prompts and stop conditions differ;
  the RL runs (B4) are the in-loop check.
- **The session A overnight RL data is indirect:** no step finished, and the lengths are assumed.

## Status after session C (2026-12-17)

Done: item 1 (MoE reproduction), option B without the cross-node TP16 point, and the MoE trainer-efficiency
follow-up (§C4-C5: host-bound at narrow width, near dense at 235B / DeepSeek-V3 width). Running: option A and C
(the `night_k` 2-GPU queue: staleness, NeMo FP8 rollout, speculative decoding, natural-length KV sizing). Open: item 2
(`d14b` TP overlap; lower priority now that `d32b-4n` shows 0.37 at TP4), and a cross-node TP16 decode point.

## Next (re-ranked 2026-12-16)

Ranked by value to the validation, given that the base MFU is deliberately optimistic and fixed by model size.

**Priority: do when convenient**

1. **Session C MoE reproduction (`m30-4n`, `m30-3n`).** Run NeMo's own Qwen3-30B-A3B recipe on 4 nodes (published
   111 s/step) to get a three-way comparison: published, our run, model. Single-GPU decode already matches with the
   expert-touch read (A2), so any remaining gap in `m30-4n` isolates expert-parallel communication and engine
   overhead. This is the source of the paper's largest validation residual (NeMo MoE median -48%).
2. **`d14b` with tensor-parallel comm overlap on.** One 8xH100 run (the same config plus Megatron's TP overlap flags).
   It decides whether the TP1->TP4 efficiency drop (0.41 -> 0.29) is real or an artefact of the resolved config.
   It backs the AReaL-32B explanation in the paper either way. Cheapest item on the list. Follow with the
   TP1/2/4 kernel profile on a single model size only if the drop survives.
3. **One long-cap RL run (16-32k cap, so few samples hit the cap).** It sets where paged KV sits between peak and
   expected sizing at realistic lengths (l8b: 0.74 / 1.14). It feeds the planned KV-sizing uncertainty range
   (see `paper/REVIEW.md`). It affects GPU counts, not the ceiling.

**Optional: only if GPUs are free**

4. **Batch-1 to 8 decode latency, 70B at TP8**, BF16 vs FP8, with and without speculative decoding. It is the term the
   ceiling scales with, but the paper already brackets it (sensitivity table: 70% / 30% decode efficiency).
5. **Cross-node weight broadcast over emulated WAN** (`tc netem`, 1-10 Gbit/s) through NeMo's real refit path.

**Dropped / low value:** s4b-g5 (the split curve is already reproduced either side of it); session D (H200).
- **Fold the proposed changes into `model.py`** only where they change conclusions. The base MFU and FP8 2x are
  kept by design.

## Additional options (2026-12-16, from the paper-validation review)

Proposed by a separate review of this data against the paper's validation and sensitivity sections. Not yet merged
into the ranking above; suggested combined order: **1 → A → 2 → B (in session C) → C → 3 → D → 5**.

- **A. Staleness sweep: `max_age` 1 / 2 / 4 / 8 on the d4b config (one node).** The paper's largest evader lever
  (sensitivity table: k = 8 raises the ceiling 4x, to 1.09e27) rests on the model's rollout-pipelining accounting
  (`k_rollout`), which has no in-loop test. The overnight o-age runs died of OOM; the fixed scripts on session B's
  setup should work. Log reward as well: 12 steps can't show learning efficiency, but they can flag gross breakage
  under staleness. Cheap and high-leverage: second after session C.
- **B. Batch-1 decode at TP 1/2/4/8 and TP16 across two nodes, BF16 and FP8, in session C.** This is the
  latency-floor term the ceiling scales with, and the only measurement that moves the ceiling directly. The paper's
  16-GPU node spans two servers, and the cross-server decode collectives are admitted as unmodelled. Folds in
  optional item 4 and promotes it, since session C already has the nodes.
- **C. NeMo-RL block-scaled FP8 rollout in-loop (retry o-b1k-fp8).** It tests FP8 on the path the paper cites rather than
  vLLM online FP8. Memory-bound vLLM FP8 gave 1.28x (8B) and 1.46x (30B-A3B) vs the 2x assumed, which would cut the
  sensitivity table's FP8 ceiling gain from 2x to about 1.4x.
- **D. d14b at TP2 x PP2.** A 405B trainer needs pipeline parallelism. This shows whether PP costs less than TP,
  i.e. whether the TP penalty (0.41 → 0.29) overstates large-trainer losses. Run it only if item 2 shows the TP drop is real.

**Housekeeping:** l8b's pre-registered prediction (479 s, ratio 0.85) differs from the current model's (545 s,
0.74), although it is a dense run. The other runs moved by about 1%. Record which model hash the cited ratios use,
or find what changed.
