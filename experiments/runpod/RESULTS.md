# RunPod profiling campaign: results

We rented H100s and ran real RL steps, decoding and trainer layers, to test the simulator (`model.py`) and the
efficiencies it assumes. Run definitions: [runs.py](runs.py). How to run: [README.md](README.md). Original plan:
[PLAN.md](PLAN.md).

**Contents**
- [Summary](#summary): each question, its answer and where the evidence is
- [Reading guide](#guide): conventions, terms, run names, and the command behind each table
- [Findings 1-14](#findings): what we concluded
- Evidence, by session:
  - [A](#a): smoke tests and decode sweep (1-2 GPUs)
  - [B](#b): dense RL runs on one node (8 GPUs)
  - [C](#c): multi-node RL, decode latency and MoE layers (32 GPUs, then 1)
  - [K](#k): staleness, FP8 rollouts and speculative decoding (2 GPUs)
  - [Q](#q): full FP8 and natural response lengths (2 GPUs)
- [What this changes](#changes): decisions for the model and the paper
- [Caveats](#caveats) and [what is left to run](#next)

---

<a id="summary"></a>
## Summary

| Question | Answer | Finding | Evidence |
|---|---|---|---|
| Does the simulator predict RL step times? | Dense: 7 of 9 runs within 10%. MoE: real steps are 11-21% slower than modelled, which hides a trainer 3x slower than modelled | [1](#f1), [4](#f4), [11](#f11) | [§B1](#b1), [§C1](#c1), [§C3](#c3) |
| Does it find the best generation/training split? | Yes, it tracks the measured curve within 8% | [2](#f2) | [§B2](#b2) |
| Is 40% trainer MFU right? | Close for dense models (34-43%, one run at 29%). 13% for a narrow MoE, but large MoE layers run near dense | [3](#f3), [11](#f11), [12](#f12) | [§B3](#b3), [§C3-C5](#c3) |
| Is rollout throughput right? | Within about 15-30% at RL batch sizes. The answer depends on how KV cache is reserved | [5](#f5), [6](#f6) | [§A2](#a2), [§B4](#b4), [§Q4](#q4) |
| Is single-sequence decoding right? | No, it is slower than modelled: 0.5-0.8x for the paper's 405B on 16 GPUs (extrapolated) | [7](#f7) | [§C2](#c2), [§K4](#k4) |
| What does speculative decoding give? | 2.1-2.4x for one sequence, 1.9x for eight | [8](#f8) | [§K3](#k3) |
| What does FP8 give? | About 1.35-1.55x per stage on large models, not 2x; nothing end to end at 4B in NeMo-RL | [9](#f9) | [§A3](#a3), [§K2](#k2), [§Q1-Q5](#q1) |
| How does staleness set the step time? | Through the version chain, which reproduces all 25 async runs within 5% | [10](#f10) | [§K1](#k1) |
| How much power do RL GPUs draw? | 40-85% of rated power | [13](#f13) | [§B5](#b5), [§C1](#c1), [§K1](#k1), [§Q3](#q3) |
| What does this do to the paper's headline? | Slow decoding costs GPUs (105k -> 189-450k for Grok-4 scale), not maximum compute. A link below ~96% of nominal speed puts Grok-4 scale out of reach | [14](#f14) | `analyse.py ceiling` |

---

<a id="guide"></a>
## Reading guide

**Ratios are measured / model.** For times, above 1 means the real run was slower than modelled. For throughput, above
1 means it was faster. The paper quotes errors the other way round, (model / measured) - 1, so a time ratio of 1.10 here
is -9% there.

**Terms**

| term | meaning |
|---|---|
| update, or learner | the whole trainer stage: log-prob pass + training pass |
| log-prob pass | the forward pass that scores the rollouts before training |
| binding stage | the stage that sets the step time |
| `k`, max age | the maximum staleness: how many versions old a trained rollout may be |
| version chain | the staleness limit on the step time (`T_stale` in the paper), [finding 10](#f10) |
| peak / expected sizing | KV cache reserved for the longest response (the default) / for the mean amount in use (prompt + half the mean response) |
| wave | one round of generation, when a batch does not fit in memory at once |
| TP, PP, EP, DP | tensor, pipeline, expert and data parallelism; `ckpt` = activation checkpointing |
| implied MFU | the trainer efficiency that would make the model match the measured update time |
| ceiling | the maximum RL compute in 180 days |

**What the model assumes:** trainer MFU 0.40, inference MFU 0.30 when compute-bound, 0.85 of peak HBM bandwidth when
memory-bound (`MFU_TRAIN`, `MFU_INF` and `BW_EFF` in `analyse.py`). Nothing here is fitted to the RL runs.

**Run names.** All RL runs are async GRPO on NeMo's math data, with separate generation and training GPUs, one step
off-policy and a 4k response cap, unless stated.

| runs | model | generation : training GPUs | what they test | section |
|---|---|---|---|---|
| `d4b`, `d8b`, `d14b` | Qwen3-4B, 8B, 14B | 4 : 4 | model size | [§B1](#b1) |
| `s4b-g2`, `-g6`, `-g7` | Qwen3-4B | 2 : 6, 6 : 2, 7 : 1 | the generation/training split | [§B2](#b2) |
| `l8b` | Qwen3-8B, 16k cap | 4 : 4 | long responses | [§B4](#b4) |
| `d8b-2n`, `d32b-4n` | Qwen3-8B, 32B | 8 : 8, 16 : 16 | several nodes | [§C1](#c1) |
| `m30-4n`, `m30-3n` | Qwen3-30B-A3B (MoE) | 16 : 16, 8 : 16 | MoE; `-tcp` turns InfiniBand off | [§C1](#c1) |
| `ks1`, `ks2`, `ks4`, `ks8` | Qwen3-4B, 8 rollouts per step | 1 : 1 | max age 1-8; `-r` is a repeat | [§K1](#k1) |
| `kb1`, `kb4` | Qwen3-4B, 256 rollouts per step | 1 : 1 | max age 1 and 4, generator full | [§K1](#k1) |
| `ks1-fp8`, `kb1-fp8` | as `ks1`, `kb1` | 1 : 1 | FP8 rollout weights | [§K2](#k2) |
| `qb-*` (async), `qs-*` (synchronous) | Qwen3-4B, 256 rollouts per step | 1 : 1 | FP8: `w8` rollout weights, `t8` trainer, `all8` both + KV cache | [§Q1-Q3](#q1) |

**Method**
- **Warm-up:** steps 1-2 of every RL run are dropped.
- **Steps:** sessions B, `kb*`, `qb*`: 12 steps, median of the 10 kept. Session C, `qs*`: 8 steps, 6 kept (4 for `m30-4n-tcp`).
  `ks*`: 30-40 steps, and the mean, because their steps alternate in length ([§K1](#k1)).
- **Predictions** were registered before each run, then re-evaluated at the run's measured lengths (mean, cv, prompt), so
  a mismatch can't come from guessing the response length.
- **Pairing:** all runs share a seed, so a given step sees the same prompts in every run. Same-step ratios resolve
  differences far below the ~5% step-to-step noise.
- **Stack:** NeMo-RL v0.8.0 (container `nvcr.io/nvidia/nemo-rl`), vLLM 0.29.0, Ray 2.58, torch 2.13 / CUDA 13.0, H100 80GB SXM
  (driver 595.112).

**Reproduce:** `python -X utf8 experiments/runpod/analyse.py <command>`, using the archived logs in `data/`.

| command | gives | section |
|---|---|---|
| `summary`, `compare <id>` | every run in one table; one run in detail | [§B1](#b1), [§C1](#c1), [§K](#k), [§Q3](#q3) |
| `stages` | each stage of each run | [§C3](#c3) |
| `rollouts` | rollout time per batch, both KV sizings | [§B4](#b4) |
| `split` | the generation/training split | [§B2](#b2) |
| `decode`, `latency` | vLLM sweep; single-sequence latency and speculative decoding | [§A2-A3](#a2); [§C2](#c2), [§K3-K4](#k3) |
| `moebench`, `moewidth`, `fp8width` | one-GPU layer benchmarks | [§C4](#c4); [§C5](#c5); [§Q2](#q2) |
| `ceiling` | the paper's headline at the measured efficiencies | [finding 14](#f14) |

`chain_measured.py` checks the version chain against the run timers, and `chain_replay.py` against a simulated schedule
([finding 10](#f10)).

**Sessions** (all done)

| session | hardware | what |
|---|---|---|
| A | 1-2x H100 | smoke tests, vLLM decode sweep (bf16 and FP8), overnight RL runs that failed ([§A4](#a4)) |
| B | 8x H100, one node | dense sizes, split sweep, one 16k run |
| C | 32x H100, 4 nodes | multi-node dense and MoE RL, small-batch decode latency to TP8 |
| MoE bench | 1x H100 | MoE against dense layers, host overhead, CUDA graphs, model width ([§C4-C5](#c4)) |
| K | 2x H100 | staleness, FP8 rollouts in the loop, speculative decoding |
| Q | 2x H100 | FP8 rollout weights, KV cache and training; natural-length KV sizing |

---

<a id="findings"></a>
## Findings

### Model accuracy

<a id="f1"></a>
#### 1. The stage terms hold for dense models, and the step time follows

Measured / model for the nine dense runs of sessions B and C ([§C3](#c3)):

| stage | ratio | exceptions |
|---|---|---|
| log-prob pass | 0.98-1.05 | `s4b-g2` 1.14, `d14b` 1.64 ([finding 3](#f3)) |
| training pass | 0.91-1.24 | `d14b` 1.35 |
| rollouts | 0.74-1.04 | `d32b-4n` 1.39, hidden behind training |
| **step** | 0.92-1.10 | `d14b` 1.41 (trainer), `l8b` 0.74 (KV sizing, [finding 5](#f5)) |

The bf16 runs of sessions K and Q at max age 1 are within 0.96-1.08 (means). Their small-batch runs at higher ages miss by more,
because the trainer's fixed costs show there ([§K1](#k1)).

- **The binding stage is named correctly in 8 of 11 runs.** Two misses (`d8b`, `d8b-2n`) are near-ties, where small stage
  errors flip the label but the step time is still right. The third (`m30-4n`) is real: the MoE trainer is 3x slower than
  modelled ([finding 11](#f11)).
- **A right total can still give wrong advice.** The model has `d8b` / `d8b-2n` rollout-bound, so it implies faster
  decoding would cut the step by ~9% / ~14%. Measured, the learner takes 303 / 151 s of a 307 / 155 s step, so it would save at
  most 1-3%. Near a tie, use the per-stage times.
- **Rollout times are weaker evidence than learner times,** which are logged directly. [§C3](#c3) uses the slowest trajectory as a
  proxy; [§B4](#b4) has a cleaner measure (`d32b-4n` becomes 1.27).

<a id="f2"></a>
#### 2. The generation/training split is right

The measured 4B split curve is reproduced within 0.92-1.03 ([§B2](#b2)).

<a id="f3"></a>
#### 3. Dense trainer efficiency is close to 0.40, and may fall with tensor parallelism

| trainer layout | run | implied MFU |
|---|---|---|
| TP1, 1-6 GPUs (data parallel) | `s4b-g7` ... `s4b-g2` | 0.41 -> 0.36 (~3% per doubling) |
| TP2, 1 and 2 nodes (8B) | `d8b`, `d8b-2n` | 0.34-0.35 |
| TP4, one node (14B, checkpointing, tightest memory fit) | `d14b` | 0.29 |
| TP4 x PP4, 4 nodes (32B) | `d32b-4n` | 0.37 |

- At TP2 the loss is in the training pass (1.19-1.24), not the forward pass (0.98-1.05).
- `d14b` is slow in both passes, which points to memory pressure rather than TP: `d32b-4n` recovers to 0.37 at TP4.
- Size, checkpointing and memory headroom change along with TP, so this is a trend, not a rule. The model keeps a flat
  0.40, which is deliberately optimistic. Evidence: [§B3](#b3), [§C3](#c3).

<a id="f4"></a>
#### 4. Dense runs on several nodes match

8B on 2 nodes is at 1.01x and 32B on 4 nodes at 1.10x. Going from 1 to 2 nodes scales linearly ([§C1](#c1)).

### Inference

<a id="f5"></a>
#### 5. Rollout throughput is within about 15-30% for dense models at RL batch sizes

This covers tens to hundreds of sequences per engine ([§A2](#a2), [§B4](#b4)). It does not cover small batches at TP2 and above
([finding 7](#f7)).

- **At long outputs, the two KV sizings mostly bracket the measurements.** Peak sizing is too slow and expected sizing too fast.
- **At natural (uncapped) lengths,** throughput is ~0.75-0.82 of expected sizing, and peak sizing is up to 2.6x pessimistic at
  a 32k cap ([§Q4](#q4)).
- **Exceptions in the RL loop:** the 32B and MoE runs are slower than both sizings ([§B4](#b4)).

<a id="f6"></a>
#### 6. MoE decoding must count the experts read by the whole batch

Reading only one token's active experts overpredicts Qwen3-30B-A3B decode throughput 1.6-4.3x. With the correction, the vLLM
sweep is at 1.03-1.65x ([§A2](#a2)), and rollouts in the RL loop take 1.11-1.28x the modelled time with peak sizing ([§B4](#b4)).

<a id="f7"></a>
#### 7. Single-sequence decoding is slower than modelled, because of communication and fixed costs

Time per token = weight reads at 0.82 of peak bandwidth + an all-reduce cost per layer that rises with TP (~7 / 12 / 17 µs at
TP2 / 4 / 8) + ~0.8 ms. The model has only the first term. This fits all eight bf16 points (8B-72B, TP1-TP8) within 3%, and FP8,
fitted separately, within 4% ([§C2](#c2), [§K4](#k4)).

- **Check:** the FP8 fit gives 53 tok/s for NVIDIA's independent 405B measurement (8x H200) of 56.
- **The paper's 405B at TP16 (extrapolated):**

  | all-reduce cost | ms per token | decode speed vs model |
  |---|---|---|
  | as within a node | ~25 (model: 17.8) | **0.72** |
  | 2x / 3x across servers (unmeasured) | 30 / 35 | 0.59 / 0.50 |

  A cost that doesn't rise with TP fits worse (within 8%) and gives 0.80 / 0.67 / 0.58, so the range is **~0.5-0.8**.

<a id="f8"></a>
#### 8. Speculative decoding roughly doubles single-sequence speed

EAGLE-3 with 3 draft tokens gives 2.1-2.4x at batch 1 and 1.9x at batch 8, at temperature 1, inside the 1.8-2.6x the
paper cites. N-gram lookup gives 1.0-1.15x ([§K3](#k3)).

- It needs few sequences per engine. The paper's ceiling has ~10 per 16-GPU node, so these figures apply there.
- The draft must follow the policy. FastGRPO trains it online; off the shelf, EAGLE-3 gave it only 1.09-1.31x at GRPO's
  high concurrency.
- It is an evader optimisation, not part of the default. At the ceiling it cancels the measured decode loss ([finding 14](#f14)).

<a id="f9"></a>
#### 9. FP8 is worth about 1.35-1.55x per stage on large models, not 2x

| where | measured | model |
|---|---|---|
| vLLM decode sweep, dense ([§A3](#a3)) | 1.1-1.3x compute-bound, 1.3-1.5x memory-bound (MoE 2-2.5x) | 1.2-2x |
| single-sequence decode, 405B at TP16 (fit, [§C2](#c2)) | ~1.5x | 2x |
| RL batch shape in vLLM ([§Q1](#q1)) | FP8 KV 1.48x, FP8 weights 1.08x, both 1.49x | 2.10x |
| rollouts in the RL loop, FP8 weights ([§K2](#k2)) | 1.12x (8 rollouts per step), 1.06x (256) | 1.66x / 1.14x |
| training, 32B-405B width ([§Q2](#q2)) | 1.34-1.39x (NeMo blockwise), 1.51-1.54x (per-tensor) | 2x |
| training, 4B layer / in the 4B loop ([§Q2](#q2)) | 1.13x / 0.88-0.92x | 2x |
| end to end, 4B ([§Q3](#q3)) | 1.00x (NeMo), 1.16x without its KV-scale recalibration | ~2x |

- **Why not 2x:** communication, fixed costs per token and the extra quantisation work don't shrink with the bytes.
- **Independent check:** Jet-RL (arXiv 2601.14243) reports 1.16x end to end (8B), up to 1.33x for rollouts and 1.41x for
  training.
- **Decision (2026-12-17):** 2x is the upper bound and ~1.5x the measured central value ([§Q5](#q5)). It is a modest lever for
  an evader.

### Pipelining

<a id="f10"></a>
#### 10. The step time follows the version chain

Stages overlap only across *different* weight versions. One version's weights are broadcast, generated on and trained on in
sequence, so, with k = max age:

    step = max(update, broadcast, (broadcast + generation + update) / (k + 1))

- **It fits.** With the measured stage times it reproduces all 25 async runs within -3% to +5% (`chain_measured.py`). It
  binds in 17 of them (median error 1.6%), where the old `generation / k` was 3-70% too slow.
- **It defines k.** Rollout, update and broadcast fully overlap from k = 2, not k = 1, so the paper's numbers are k = 2
  numbers ([finding 14](#f14)). `model.py` has had this term since 2026-12-18.
- **Raising the max age from 1 to 4 cut the step 2.1x** (12.0 -> 5.8 s) with spare generator capacity, until the trainer became
  the limit. With a full generator the sustained rate did not improve ([§K1](#k1)).
- **The schedule is modelled correctly.** An event-by-event replay (`chain_replay.py`, 4,000 random cases) matches within
  0.1% at k_b = 1 and wherever stages fully overlap. Below that at k_b > 1 the model is never too fast (1% slow on average).
- **Not included:** variation between steps. If every stage varies by 10%, the headline's balanced step is 7% longer.
- **Not tested:** a broadcast as long as the other stages (at most 1.2 s here), and the gain beyond k ≈ 2.5, where the
  trainer took over. The learning cost of staleness is left to the paper's literature review.

### MoE training

<a id="f11"></a>
#### 11. The MoE trainer runs at 0.13 MFU, but the step time hides it

NeMo's MoE recipe reproduces (115 s against 111 s published). Its trainer takes 109 s against 35 s modelled.

| run | rollouts, measured / model | update, measured / model | step, measured / model |
|---|---|---|---|
| `m30-4n` (16 : 16) | 116 / 96 s | 109 / 35 s | 115 / 96 s |
| `m30-3n` (8 : 16) | 214 / 192 s | 109 / 35 s | 212 / 192 s |

- **Why the step looks fine:** the model expects rollouts to set the step in both runs, so the trainer error never shows.
  In `m30-4n` rollouts and updates are really near-tied, and the trainer waits only 2.5 s per step.
- **It explains little of the paper's MoE benchmark errors.** At 0.13, the same NeMo row (Qwen3-30B-A3B, 32 GPUs) goes
  from -14% to -2%, and the GB200 30B-A3B rows from -75 / -84% to -59 / -63%. The other H100 30B-A3B row, Qwen3-235B and
  most DeepSeek-V3 rows don't move, because modelled rollouts still set the step. Evidence: [§B4](#b4), [§C1](#c1), [§C3](#c3).

<a id="f12"></a>
#### 12. The MoE trainer loss comes from narrow layers, not from MoE as such

- **Cause:** fixed CPU work of ~3-8 ms per layer per micro-batch, which Qwen3-30B-A3B's small layers can't hide. CUDA graphs
  remove it ([§C4](#c4)).
- **Large models:** at Qwen3-235B and DeepSeek-V3 width the GPU is the limit: 0.48-0.53 training efficiency, 0.84-0.90
  of dense, and CUDA graphs gain nothing ([§C5](#c5)). Don't carry the 0.13 over to them.
- **Limit of the test:** one GPU, without the all-to-all between experts, so 0.84-0.90 is an upper bound.
- **Other evidence:** NeMo's Qwen3-235B row is within 6% of the model on H100. Its DeepSeek-V3 row is 2.6x slower than
  modelled, but with short (~730-token) responses dominated by overheads per step. DeepSeek-V3's own pre-training works
  out at ~0.35 of BF16 peak (2.664M H800-hours, 14.8T tokens, 37B active; FP8, cross-node EP).

### Power

<a id="f13"></a>
#### 13. RL GPUs draw 40-85% of rated power on average

It depends on how busy the layout keeps both pools. The 95th percentile is ~700 W throughout.

| layout | mean W per H100 | share of 700 W |
|---|---|---|
| balanced, large batches, one node (`d4b`, `d8b`, `kb*`, `qb*`) | 520-600 | 75-86% |
| update-bound, several nodes (session C) | 360-400 | 52-57% |
| one side idle (`s4b-g2`, `s4b-g7`), synchronous (`qs*`) | 280-380 | 40-54% |
| small batches (`ks*`) | 280-350 | 40-50% |

- FP8 lowers this by a further 5-15% at the same work ([§Q3](#q3)).
- The paper's site power (700 W x 1.96 x 1.2 per GPU) assumes rated power. If the non-GPU share is fixed, a MW holds
  1.1-1.4x more GPUs at the measured draw (~660-820 H100s, not ~600).
- Single-sequence decode nodes, the ceiling's inference shape, were not logged. Small-batch runs suggest the low end.

### The paper's ceiling

<a id="f14"></a>
#### 14. At k = 2, slower decoding costs GPUs, not maximum compute; a slower link breaks the headline

`analyse.py ceiling`: Llama-3.1-405B, 180 days, 1 Gbps, 16x compression, 1.5M GPUs, each k at its best split. Updated
2026-12-24 for the exact solver, so some GPU counts differ from earlier copies.

| case | k = 2 ceiling | GPUs there | binds | GPUs for 2.5e26 | k = 1 ceiling |
|---|---|---|---|---|---|
| modelled (paper default) | 2.61e26 | 134k | broadcast | 105k | 2.47e26 |
| trainer MFU 0.40 -> 0.20 | 2.61e26 | 166k | broadcast | 135k | 2.47e26 |
| decode x0.72-0.80 (as within a node) | 2.61e26 | 188-200k | broadcast | 181-189k | 2.12-2.24e26 |
| decode x0.5-0.6 (2-3x slower across servers) | 2.60-2.61e26 | 264k-1.5M | broadcast / chain | 224-450k | 1.73-1.92e26 |
| decode x0.5-0.72 + speculative decoding x2 | 2.61-2.84e26 | 134k-1.5M | broadcast / chain | 101-105k | 2.47-2.61e26 |
| link at 0.72 / 0.88 of nominal (AuroraRL) | 2.02 / 2.29e26 | 1.5M / 99k | chain / broadcast | out of reach | 1.88 / 2.29e26 |
| link as above, decode x0.6, speculative x2 | 2.14 / 2.45e26 | 1.5M | chain | out of reach | 1.88 / 2.29e26 |
| FP8 at measured decode (as modelled: 5.21e26) | 4.31-5.04e26 | 1.5M | chain | 67-77k | 2.88-3.36e26 |
| FP8 at measured decode + speculative x2 | 5.21e26 | 127-193k | broadcast | 49k | 4.12-4.59e26 |

- **The headline is a k = 2 number** ([finding 10](#f10)). A true k = 1 reaches 2.47e26, and only with the whole 1.5M stock
  (2.05e26 on 134k GPUs).
- **Slower decoding is hidden at k = 2** by a second batch in generation, which takes more inference GPUs. At k = 1 there is no
  such slack: 2.12e26 at x0.72, and Grok-4 scale is out of reach.
- **The margin is only 4%, and it belongs to the broadcast.** A link below ~0.96 of the nominal 1 Gbps misses 2.5e26 at any GPU
  count, and published runs got 0.72-0.88. More compression or a higher k buys it back (k = 4: 4.9e26).
- **Trainer MFU can't stand in for slow decoding.** It moves GPU counts only, and by less (135k at 0.20, against 189k at
  decode x0.72).
- **The multipliers are relative to the model's speed,** which already uses 0.85 of peak bandwidth, so x0.72 is ~0.61 of
  peak. They also scale the KV and fixed terms, which matters little at batch ~1.
- **Long tails:** the paper charges the mean response length, so the longest responses span several versions. The longest
  is 2.3x the mean at a 16k cap (`l8b`) and 3-4x uncapped ([§Q4](#q4)).

---

# Evidence by session

<a id="a"></a>
## Session A: smoke tests, decode sweep, overnight runs

<a id="a1"></a>
### A1. Smoke tests: e0a, e0b (Qwen2.5-1.5B, NeMo quickstart config)

> **Result:** the length, throughput and stage measurements match NeMo's own logs.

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

<a id="a2"></a>
### A2. vLLM decode sweep, bf16

> **Result:** dense throughput is within about 15-30% of the model, between the two KV sizings at long outputs. MoE decoding is
> right only with the batch-wide expert reads. Findings [5](#f5) and [6](#f6).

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
  dense 8B/32B; the 30B-A3B MoE sits closer to expected here, but not in the RL loop, where it is slower than both ([§B4](#b4)).
- **MoE expert-read correction:** without it the model reads only one token's active experts per decode step and overpredicts
  throughput 1.6-4.3x. With it the 1k configs are within 3-14%. The residual 4k/16k gap (1.2-1.65x) suggests the
  MoE KV or concurrency accounting is pessimistic.

<a id="a3"></a>
### A3. FP8 decode (vLLM online FP8)

> **Result:** FP8 speeds up dense decoding by 1.1-1.5x, less than modelled, and the MoE by 1.5-2.5x. [Finding 9](#f9).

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
- **Caveat:** NeMo-RL's FP8 rollout uses block-scaled FP8, a different kernel path. Its first RL test failed on setup ([§A4](#a4));
  [§K2](#k2) and [§Q1](#q1) have the working ones.

<a id="a4"></a>
### A4. Overnight RL runs on 2 GPUs (Qwen3-1.7B, quickstart config): failed, partial data

> **Result:** no RL step completed. The time to the first training step is roughly as modelled, with assumed lengths.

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

<a id="b"></a>
## Session B: one node, 8x H100 (Megatron trainer)

Configs are derived from NeMo's dense async performance recipe, scaled down to one node: 64 prompts × 32 samples
(2,048 rollouts per step), 4k length cap, vLLM TP1 per generation GPU. Larger configs use activation checkpointing
("ckpt") and log-prob micro-batch 1 to fit in memory.

<a id="b1"></a>
### B1. Step time

> **Result:** five of seven runs are within 10%. `d14b` misses in the trainer ([§B3](#b3)) and `l8b` in KV sizing ([§B4](#b4)). [Finding 1](#f1).

| run | config | E[R] | binding stage | step (meas) | step (model) | step ratio | rollout ratio | update ratio |
|---|---|---|---|---|---|---|---|---|
| d4b | 4B, 4 gen : 4 train, TP1 | 3,212 | rollout | 215 s | 217 s | 0.99 | 0.99 | 1.07 |
| d8b | 8B, 4:4, TP2 | 3,233 | update | 307 s | 285 s | 1.08 | 0.91* | 1.17 |
| d14b | 14B, 4:4, TP4, ckpt | 3,156 | update | 831 s | 590 s | **1.41** | 0.79* | **1.40** |
| s4b-g2 | 4B, 2:6 | 3,204 | rollout | 373 s | 403 s | 0.92 | 0.92 | 1.10 |
| s4b-g6 | 4B, 6:2 | 3,204 | update | 293 s | 284 s | 1.03 | 1.04* | 1.02 |
| s4b-g7 | 4B, 7:1, ckpt | 3,206 | update | 691 s | 711 s | 0.97 | 1.00* | 0.97 |
| l8b | 8B, 16k cap, ckpt | 7,190 | rollout | 405 s | 545 s | **0.74** | 0.74 | 0.93 |

\* Update-bound run: the rollout figure is the slowest trajectory per batch, a lower bound when a batch needs
several generation waves. [§B4](#b4) has a cleaner measure.

<a id="b2"></a>
### B2. Split sweep (4B, 8 GPUs)

> **Result:** the model reproduces the curve and where the limit moves from rollouts to the trainer. [Finding 2](#f2).

| generation : training GPUs | 2:6 | 4:4 | 5:3 | 6:2 | 7:1 |
|---|---|---|---|---|---|
| measured | 373 s | 215 s | not run | 293 s | 691 s |
| model | 403 s | 217 s | 190 s (predicted optimum) | 284 s | 711 s |

The model tracks the whole curve (0.92-1.03) and gets the regime change right: rollout-bound below 5 generation
GPUs, update-bound above. Its predicted optimum (5:3) is untested.

The runs aren't identical: `s4b-g2` generated 64 x 30 = 1,920 responses per step (the others 2,048), with a log-prob
microbatch of 1 and an allocator override, and 7:1 adds checkpointing. Per response (median steps), throughput is
5.15 / 9.53 / 6.99 / 2.96 responses/s against 4.76 / 9.44 / 7.21 / 2.88 modelled. 2:6 -> 4:4 gains 1.85x (1.98x on
means) vs 1.98x modelled; 6:2 is 27% slower than 4:4 (31% on means) vs 24% modelled. So the ranking holds and the
curvature is looser. The 5:3 optimum is predicted only 17 s better than the measured 4:4, less than the model's miss
at 2:6, so the curve supports avoiding gross imbalance more firmly than moving one GPU.

<a id="b3"></a>
### B3. Trainer efficiency by parallel layout

> **Result:** MFU falls from 0.41 to 0.36 with data parallelism, and is lower in the TP2 and TP4 runs. Session C then showed
> that TP4 is not the main cause for `d14b` ([§C3](#c3)). [Finding 3](#f3).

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
- **The TP runs are lower.** In `d14b` (TP4) both passes slow down: its log-prob pass runs at ~0.26, against ~0.37-0.44 for the
  4B and 8B runs.
- **Log-prob micro-batch 1 isn't the cause:** s4b-g6 uses it too and still reaches 0.39.
- **First suspect:** the config overlaps data-parallel gradient traffic with compute but not tensor-parallel traffic, which
  therefore adds to the step and grows with TP.
- **Later evidence:** `d32b-4n` reaches 0.37 at TP4, so memory pressure is the likelier cause for `d14b` ([§C3](#c3)). TP,
  model size and checkpointing change together across these runs; item 6a in [what is left to run](#next) would separate them.

<a id="b4"></a>
### B4. Rollout time and KV sizing (all RL runs, `analyse.py rollouts`)

> **Result:** the 8B and 14B runs fall between the two KV sizings, and the gap is widest for long, varied responses. The
> 32B and MoE runs are slower than both. Findings [5](#f5), [6](#f6) and [11](#f11).

**Method.** The first two batches are generated together, before any trainer update, so half the time until both finish is the
time per batch. Later trajectories overlap the next batch, so their durations overstate it. In the four runs where rollouts set
the step (`d4b`, `s4b-g2`, `l8b`, `m30-3n`) this is 1-9% above the step time, so it is slightly high.

Seconds; the ratio in brackets is measured / model:

| run | config | batch 1 / 2 finished | per batch | step | model, peak sizing | model, expected sizing |
|---|---|---|---|---|---|---|
| `d4b` | 4B, 4 : 4 | 393 / 442 | **221** | 215 | 217 (1.02) | 209 (1.06) |
| `s4b-g2` | 4B, 2 : 6 | 730 / 811 | **405** | 373 | 403 (1.00) | 391 (1.04) |
| `s4b-g6` | 4B, 6 : 2 | 289 / 305 | **152** | 293 | 144 (1.06) | 139 (1.09) |
| `s4b-g7` | 4B, 7 : 1 | 250 / 256 | **128** | 691 | 129 (0.99) | 119 (1.08) |
| `d8b` | 8B | 439 / 505 | **253** | 307 | 285 (0.89) | 249 (1.02) |
| `d8b-2n` | 8B, 2 nodes | 264 / 276 | **138** | 155 | 154 (0.90) | 126 (1.10) |
| `l8b` | 8B, 16k cap | 655 / 852 | **426** | 405 | 545 (0.78) | 354 (1.20) |
| `d14b` | 14B | 664 / 752 | **376** | 831 | 487 (0.77) | 332 (1.13) |
| `d32b-4n` | 32B, 4 nodes | 393 / 424 | **212** | 317 | 167 (1.27) | 167 (1.27) |
| `m30-4n` | MoE, 16 : 16 | 216 / 232 | **116** | 115 | 96 (1.21) | 62 (1.87) |
| `m30-3n` | MoE, 8 : 16 | 404 / 427 | **214** | 212 | 192 (1.11) | 123 (1.74) |
| `m30-4n-tcp` | MoE, 16 : 16 | 219 / 236 | **118** | 112 | 92 (1.28) | 59 (2.00) |

- **The 8B and 14B runs fall between the two sizings,** as in the decode sweep ([§A2](#a2)). vLLM allocates the cache as
  responses grow.
- **The gap grows with length variance:** peak sizing charges every slot for the longest response, which hurts most when
  lengths vary widely (`l8b`: cv 0.77).
- **The 4B runs barely depend on the sizing.**
- **The 32B run is slower than both.** Its vLLM engines run at TP4, so a likely cause is the all-reduce cost of [§C2](#c2).
- **The MoE runs are slower than both,** and expected sizing is far too fast (1.7-2.0x).

<a id="b5"></a>
### B5. Weight sync, lengths and power

> **Result:** weight sync is negligible inside a node, and about 60% of responses hit the 4k cap. [Finding 13](#f13) (power).

- **Weight sync (trainer → generators) is negligible on one node:** 0.2-1.1 s per step against 0.0-0.1 s
  modelled, i.e. 15-78 GB/s effective vs 400 GB/s assumed. It's a fixed overhead, not bandwidth-limited, and under
  0.5% of any step. It only matters across WAN, where the model uses WAN bandwidth.
- **Lengths** (Qwen3 thinking, math):
  - 4k cap: E[R] ≈ 3.2k for 4B/8B/14B alike, with ~60% of samples cut off at the cap, so E[R] is a lower bound.
  - 16k cap: mean 7,190, median 5,477, cv 0.77, 15% cut off; the longest response per step averages 2.3x the
    step's mean.
- **Power (mean per GPU):**
  - balanced layouts: 550-560 W (4B, 8B), 450-510 W (`d14b`, `l8b`)
  - one side idling: 280-360 W (s4b-g7, s4b-g2)
  - p95 is ~700 W throughout

---

<a id="c"></a>
## Session C: 4 nodes, 32x H100 (2026-12-17)

RunPod Instant Cluster, InfiniBand between nodes (`NET/IB` confirmed). 8 steps per run, steps 1-2 dropped (6 steady
steps; 4 for `m30-4n-tcp`). Setup failures and fixes (volume full, NCCL CollNet mismatch, checkpoint-conversion
race, DeepEP compile) are fixed in the scripts (`pod/ray_cluster.sh`, `pod/bootstrap.sh`, `pod/cluster_night.sh`). 4k cap,
so ~60% of samples hit the cap as in session B.

<a id="c1"></a>
### C1. RL step time on several nodes

> **Result:** dense runs are within 10%. The MoE step is 11-21% slower than modelled, with a trainer at 0.13 MFU.
> Findings [4](#f4) and [11](#f11).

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
- **The trainer sets the MoE step, narrowly.** It waits only 2.5 s per step for rollouts. Training plus log-probs take
  109 s against the model's 35 s, and rollouts ~116 s per batch ([§B4](#b4)). Implied trainer MFU on active parameters: 0.13
  (the model assumes 0.40). [§C4](#c4) finds the cause.
- **MoE decode holds up in the loop.** With the rollout binding (`m30-3n`), measured/model is 1.11 with the
  expert-touch read (1.35 against the pre-registered 3-wave value). Without the fix the model would predict 77 s
  (2.8x too fast).
- **Turning InfiniBand off changed nothing (112 vs 115 s), but the TCP fallback isn't confirmed**, so this doesn't show
  that inter-node bandwidth is irrelevant. Plausible either way: the MoE trainer is EP8 inside a node and PP2 across
  nodes, with no data-parallel gradient all-reduce, so little crosses nodes. Caveat: the run logged no NCCL transport
  line, so it isn't confirmed that the weight sync really fell back to TCP (it still moved 61 GB in 0.6 s, ~107 GB/s,
  faster than plausible for TCP).
- **Dense multi-node is accurate.** `d8b-2n` 1.01x; 1 -> 2 nodes gives 307 -> 155 s, linear (model 285 -> 154).
  `d32b-4n` 1.10x at MFU 0.37.
- **The TP penalty is not just TP degree:** `d32b-4n` trains at TP4 x PP4 with MFU 0.37, against 0.29 for `d14b`
  at TP4 on one node (which also had checkpointing and log-prob micro-batch 1). Larger per-GPU matrices hide
  TP communication better; `d14b` may be the outlier.
- **Weight sync across nodes:** 61-66 GB in 0.5-0.7 s (~100-130 GB/s effective vs 400 GB/s assumed); under 1% of
  any step.
- **Power:** 360-400 W mean per GPU (52-57% of TDP), p95 ~690 W, lower than the single-node runs (450-560 W):
  the update-bound runs leave generation GPUs partly idle.

<a id="c2"></a>
### C2. Small-batch decode latency (vLLM, `analyse.py latency`)

> **Result:** single-sequence decoding takes 1.2-2.3x the modelled time, because of all-reduces and a fixed cost per
> token. Carried to the paper's 405B, that is 0.5-0.8x the modelled speed. [Finding 7](#f7).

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

**Fit** (least squares, batch 1, bf16 and FP8 fitted separately, 8 points each incl. [§K4](#k4); `analyse.py latency`):
`ms/token = a x (weight GB per GPU) + c(TP) x (2 all-reduces x layers, if TP > 1) + fixed`

| | bandwidth term | per all-reduce, TP2 / TP4 / TP8 | fixed | fit error |
|---|---|---|---|---|
| bf16, c rising with log2(TP) | 0.366 ms/GB = **0.82 of peak** | 7 / 12 / 17 µs | 0.76 ms | ±3% |
| FP8, c rising with log2(TP) | 0.403 ms/GB = 0.74 of peak | 10 / 13 / 17 µs | 1.18 ms | ±4% |
| bf16, flat c (earlier fit) | 0.344 ms/GB | 16.5 µs at every TP | 0.70 ms | ±8% |

- **Bandwidth term:** the model's `bw_eff` 0.85 is about right for bf16; FP8 weights read less efficiently at batch
  1 (0.74).
- **Communication term:** the model has none, which is why its error grows with TP and with layers per GPU-byte: at
  TP8 on 8 GB/GPU it doubles the time. The per-all-reduce cost rises with TP in both precisions independently. The
  flat fit over-predicts every TP2 point (0.88-0.95) and under-predicts TP8. A cost growing with the number of peers is
  what custom all-reduce and NCCL both do at small messages.
- **Fixed:** ~0.7 ms per token (1.2 ms for FP8: activation quantisation).

**Check against an independent measurement:** the FP8 fit, scaled to H200 bandwidth, gives 405B at TP8 53 tok/s;
NVIDIA measured 56 tok/s.

**Carried to the paper's headline (405B, TP16, H100; all-reduce extrapolated to ~21 µs at TP16):**

| all-reduce cost | bf16 ms/token | vs model (17.8 ms) | FP8 ms/token | FP8 speed-up |
|---|---|---|---|---|
| intra-node-like (TP-rising fit; flat fit in brackets) | 24.7 (22.3) | 0.72 (0.80) | 16.6 | 1.49x |
| 2x across nodes | 30.0 (26.5) | 0.59 (0.67) | 21.9 | 1.37x |
| 3x across nodes | 35.4 (30.6) | 0.50 (0.58) | 27.1 | 1.31x |

The 16-GPU node spans two servers, so the cross-node rows are the realistic range (TP16 across nodes was not measured).
FP8's gain shrinks as the all-reduce share grows, because that term doesn't scale with bytes. Splitting the node as TP8
x PP2 instead avoids the cross-node all-reduce, but at batch 1 the two stages run in series: ~40 ms per token, worse
than any TP16 row. At k = 2 this term sets the GPU count rather than the ceiling ([finding 14](#f14)): Grok-4 scale needs 189k
GPUs at x0.72 and 450k at x0.5, against 105k modelled.

Speculative decoding and natural lengths were run later, on 2 GPUs ([§K3](#k3), [§Q4](#q4)).

<a id="c3"></a>
### C3. Every stage of every run (`analyse.py stages`)

> **Result:** dense forward passes are almost exact and training passes up to 1.24x slow. The MoE trainer is 2.5-3.4x
> slow in both passes. Findings [1](#f1), [3](#f3) and [11](#f11).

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

- **Dense forward passes are modelled almost exactly:** log-prob 0.98-1.05 in 7 of 9 dense runs, at TP1, TP2 and
  TP4 x PP4 (s4b-g2 1.14, d14b 1.64).
- **The dense TP penalty is in training, not the forward pass:** TP2 runs 1.19-1.24 on training but 0.98-1.05 on
  log-probs. It sits in the backward pass, gradient handling or optimizer.
- **d14b is an outlier, not the TP4 trend:** its forward pass alone is 1.64x, while `d32b-4n` at TP4 x PP4 is 0.99.
  The likely cause is memory pressure: the tightest trainer fit (log-prob micro-batch 1, expandable segments),
  not TP degree.
- **Hidden rollouts are mostly right too:** 0.79-1.04 for dense runs with this proxy ([§B4](#b4) has a cleaner measure). The
  exception is `d32b-4n` (1.39; 1.27 in [§B4](#b4)), whose vLLM engines run at TP4 in the compute-bound regime, consistent
  with [§C2](#c2)'s all-reduce cost. The stage is hidden behind training, so the step is unaffected.
- **MoE loses efficiency in both trainer passes:** 2.5-2.7x on the forward-only log-prob pass and 3.4x on training.

<a id="c4"></a>
### C4. Where MoE training loses efficiency (1x H100, `analyse.py moebench`)

> **Result:** fixed CPU work per layer leaves the GPU idle at NeMo's micro-batch size. CUDA graphs remove it and restore
> 0.40 training efficiency. [Finding 12](#f12).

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

**Testing the CPU-bound explanation** (second run: CPU-side profile, token-count sweep, sync-free variant):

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
- **For the paper:** at this width, MoE trainer efficiency is set by software overhead, not hardware: ~0.13 as NeMo
  ships it, and ~0.40-0.44 on one GPU slice once the host overhead is removed, shown directly with CUDA graphs and
  padded routing at NeMo's own micro-batch size (no extra memory). The 0.13-0.40 range stands; an evader with
  engineering effort sits at the top of it. Still unmeasured: what the EP8 all-to-all and pipeline add on top (the ~1.5x
  between this bench and Session C).

Caveats: GPU-busy above 100% at large batches means overlapping kernels (multi-stream grouped GEMM), so it is only
a rough idle indicator. Module times are forward only. Random routers spread tokens evenly; trained routers are less
balanced, which would make the real case worse, not better. The cross-GPU dispatch was not measured (one GPU).
Host-bound timings vary run to run (dense at 4k: 6.6 vs 12.1 ms forward between the two runs); the 16k (GPU-bound)
figures repeat within ~3%. The CPU profile inflates wall time; the blocked and launch shares are what matter.

<a id="c5"></a>
### C5. MoE efficiency against model width (1x H100, `analyse.py moewidth`)

> **Result:** the loss is specific to narrow layers. Qwen3-235B and DeepSeek-V3 layers train at 0.84-0.90 of dense. [Finding 12](#f12).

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
- **Graph correctness check:** graphed forward outputs equal eager exactly (relative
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

<a id="k"></a>
## Session K: 2x H100, one generation GPU : one training GPU (2026-12-17)

Qwen3-4B, NeMo's async dense recipe (Megatron trainer, whole model on one GPU with checkpointing), 4k cap, then the
decode-latency sweep. All 9 RL runs finished. The natural-length configs failed on a tokeniser bug and
were rerun in session Q ([§Q4](#q4)).

Two measurement corrections apply to this session (both now flagged by `analyse.py compare`):
- **Mean, not median.** At low staleness the rollout-bound runs alternate long and short steps (21, 7, 21, 7 s:
  batches finish in pairs), so the median understates the time per step by 14-36%. The mean (total time / steps)
  is the throughput figure, and it repeats: `ks1` 11.9 s vs `ks1-r` 12.1 s (medians 9.8 vs 11.0). No earlier run is
  affected (mean/median within 4%).
- **Buffer drawdown.** `kb4` reports 91 s/step, but its rollout buffer drained from ~3 batches to ~1-2 over the
  window: the trainer ate a backlog built during warm-up. The generator's sustained rate was ~100-118 s per batch.

<a id="k1"></a>
### K1. Staleness and rollout pipelining (`ks*`: 8 rollouts/step; `kb*`: 256 rollouts/step)

> **Result:** a higher max age hides rollouts until the trainer sets the step (12.0 -> 5.8 s), but gives no clear gain
> with a full generator. The step follows the version chain. [Finding 10](#f10).

Mean step time over full-age steps (s); model pre-registered at hash `6f7d773d`:

| run | max age | binding (measured) | measured | model | meas/model | trainer (logprob + train) |
|---|---|---|---|---|---|---|
| ks1 / ks1-r | 1 | rollout | 11.9 / 12.1 | 11.1 | 1.08 | 4.7 |
| ks2 | 2 | rollout (partly hidden) | 8.4 | 6.8 | 1.24 | 4.8 |
| ks4 | 4 | trainer | 5.8 | 4.7 | 1.23 | 4.6 |
| ks8 | 8 | trainer | 5.7 | 3.5 | 1.63 | 4.8 |
| kb1 | 1 | rollout | 112.5 | 115.4 | 0.97 | 97 |
| kb4 | 4 | generator (sustained) | ~100-118 (91 from backlog) | 112.6 | ~0.9-1.05 | 90 |

- **Spare-concurrency regime:** 12.0 -> 8.4 -> 5.8 -> 5.7 s. Pipelining hides the rollout until the trainer floor;
  the model's `max(rollout / k, update)` shape is right. The misses at age 4-8 are the floor, not the pipelining
  term: the trainer runs at 0.21 MFU on these 25k-token steps (vs 0.39-0.42 on `kb`'s 850k-token steps), i.e.
  ~2 s fixed per update plus ~1 s other per-step overhead. With the measured floor (5.8 s) in place of the model's
  2.7 s, the model gives 11.1 / 6.8 / 5.8 / 5.8 against 12.0 / 8.4 / 5.8 / 5.7.
- **Range tested:** the rollout (12 s) is only ~2.5x the trainer floor (~4.7 s), so ages above ~2.5 can only show
  the floor. Pipelining is measured as rollout-bound at age 1-2 (gain 1.43x vs 1.63x modelled). Ages 4 and 8 confirm
  that the rollout is hidden, not that it is divided by 4 or 8. The paper's k sweep (k = 8 -> 7.8e26)
  uses the untested part. The mechanism is close to an identity when the generator has spare concurrency, so this is a
  moderate gap. A direct test needs rollout ≫ trainer (one prompt, 4-8 long samples, 16k cap).
- **Full-generator regime:** evidence against a large sustained gain, not proof of none (kb1 112.5 s; kb4 ~100-118 s
  sustained), consistent with the model (115 -> 113). Counting batches in and out of the buffer (16 prompts per
  update) gives ~101 s per arriving batch for `kb1` and ~116 s for `kb4`, but one batch either way moves the latter
  to 101-135 s, so neither ordering is established. A longer `kb4` would pin this down; the 10-step window was
  shorter than the buffer's drain.
- **Age -> k mapping: `k = age`, through the version chain.** At age 1 the generator holds up to two batches, and each
  version still has to be generated on and then trained on within two steps: (0.1 + 19.3 + 4.7 + 0.8 overhead) / 2 =
  12.5 s against 12.3 s measured over all steady steps. `ks2`: 8.9 against 8.7 s. This also explains the alternating
  steps at age 1: the long ones are about one generation, the short ones about one update
  (`chain_measured.py`). The generation time here is the measured slowest trajectory, ~2x the
  model's single-batch estimate (the batch ends at its longest response, ×1.29 here with 54% of samples at the cap;
  per-token latency ×1.3-1.6, below). That is why the pre-registered model, which divides its own shorter rollout by
  k, also lands close at age 1 (1.08).
- **In-loop decode latency matches the batch-1 fit ([§C2](#c2)) plus a KV term:** slowest trajectory 19.3 s for ~4,000
  tokens = 4.8 ms/token; fit 0.363 x 8.05 GB + 0.58 ms + KV of ~10 in-flight sequences (~2.9 GB x 0.363) = 4.6 ms
  (0.96). FP8: 4.05 ms measured vs 3.8 ms (0.93). The model's own per-token figure (weights at 0.85 of peak, no
  fixed term) is 2.8-3.6 ms.
- **Other read-outs:** weight sync 0.1 s (66 GB/s effective, one node); FP8 sync 0.3-0.4 s (quantisation on refit).
  Power: 300-350 W mean per GPU on the small-batch runs (~45% of TDP), 570-600 W on the 256-rollout runs.

<a id="k2"></a>
### K2. FP8 rollout weights in the RL loop

> **Result:** 1.06-1.12x at 4B, because fixed costs and KV reads don't shrink. [Finding 9](#f9).

| regime | bf16 | FP8 | speed-up | model |
|---|---|---|---|---|
| 8 rollouts/step (weight-read-bound) | 12.0 s | 10.7 s | **1.12x** | 1.66x |
| 256 rollouts/step (KV-read-bound) | 112.5 s | 105.8 s | **1.06x** (same-step ratio 1.06 ± 0.02) | 1.14x |

Why the small-batch gain is small: at this size each decode step pays a fixed ~0.6 ms (bf16) / ~1.1 ms (FP8) plus
KV reads that FP8 weights do not shrink, so halving 8 GB of weights saves only ~1 of ~4.8 ms ([§C2](#c2) fit, which
predicts the measured per-token times within 7%). This is the third measurement of the same thing (vLLM decode
sweep 1.1-1.3x, Session C fit ~1.5x at 405B TP16, now in-loop 1.06-1.12x at 4B).

<a id="k3"></a>
### K3. Speculative decoding on real reasoning (`latency.py --mode real`, temperature 1)

> **Result:** EAGLE-3 gives 2.1-2.4x at batch 1 and 1.9x at batch 8. [Finding 8](#f8).

| model | TP | batch | no spec (tok/s/seq) | n-gram | EAGLE-3 |
|---|---|---|---|---|---|
| Qwen3-8B | 1 | 1 | 153 | 1.08x | **2.12x** |
| Qwen3-8B | 1 | 8 | 142 | 1.01x | **1.93x** |
| Qwen3-32B | 2 | 1 | 74 | 1.15x | **2.37x** |
| Qwen3-32B | 2 | 8 | 72 | 1.05x | **1.93x** |

32 self-written math problems, chat template with thinking, 2,048-token outputs, drafts `RedHatAI/Qwen3-*-speculator.eagle3`.
The no-spec rates match the fixed-length sweep (8B: 6.5 vs 6.8 ms/token; 32B TP2: 13.5 vs 13.5 ms).
- **EAGLE-3 roughly doubles single-sequence decode at temperature 1;** n-gram lookup does little on fresh reasoning
  text. Acceptance rates were not recorded (vLLM's metrics API changed; `acceptance: null`).
- **Caveats for RL use:** the gain shrinks with batch (1.9x at 8, and less once decode turns compute-bound at high
  concurrency, the usual RL generator state); the draft head is trained on the base model and must be retrained
  as the policy drifts. Speculative sampling with rejection is distribution-preserving, so it does not bias the
  rollouts.
- **Literature:**
  - FastGRPO (arXiv 2509.21792): off-the-shelf EAGLE-2/HASS/EAGLE-3 gave only 1.09-1.31x inside GRPO (high
    concurrency, drifting policy), and 2.35-2.72x end to end once the draft is concurrency-aware and trained online.
  - SPEC-RL (arXiv 2509.23232): reusing the previous epoch's rollouts of the same prompt as drafts cuts rollout
    time 2-3x with no draft model, though acceptance falls with policy drift and asynchrony. That lever is much
    stronger than the prompt-lookup n-gram measured here, and an evader training several epochs on a fixed prompt
    set has it.
- **For the paper:** an evader whose rollouts are latency-bound (405B at TP16, [§C2](#c2)) can recover the lost speed with speculative
  decoding. At k = 2 it returns the GPU count to ~101-105k, and the ceiling stays near the broadcast limit, 2.61-2.84e26
  ([finding 14](#f14)).

<a id="k4"></a>
### K4. Small-batch decode latency: more points for §C2

> **Result:** the [§C2](#c2) fit holds. [Finding 7](#f7).

New: Qwen3-32B TP1 FP8 (14.3 ms/token at batch 1), TP2 bf16 (13.5), TP2 FP8 (9.0). The [§C2](#c2) fit predicts 13.9 /
14.5 / 9.6 (1.03 / 0.93 / 0.94): it stands, perhaps overcounting the all-reduce term slightly at TP2. The 8B TP1/TP2
configs were not rerun (results from Session C already on the volume). These points are included in the [§C2](#c2) fit.
The TP2 points are where the flat-cost fit fails (0.93-0.95), which led to the TP-rising fit.

---

<a id="q"></a>
## Session Q: full quantisation, 2x H100 (2026-12-17)

What the paper's FP8 lever assumes (1-byte weights and KV, 2x compute in rollout and training), measured three ways:
in the RL loop (`runs.py` phase Q: Qwen3-4B, `kb1`'s setup: 256 rollouts/step, 4k cap, 1 gen : 1 train GPU), in vLLM
directly at the same batch shape, and per layer vs model width for training. FP8 training is NeMo's H100 recipe
(e4m3, blockwise scaling, bf16 master weights). Setup notes:
- **NeMo-RL v0.8.0 refuses an FP8 KV cache with async rollouts.** The async runs (`qb-*`) therefore cover weights x
  trainer; the synchronous runs (`qs-*`: generate, then train) carry the KV factor.
- **Every Q run offloads 30% of the optimizer state to the CPU** (the FP8 trainer ran out of memory without it), bf16
  baselines included. It costs nothing measurable: `qb-bf16` vs `kb1` update 93.5 vs 97.2 s.
- FP8 engaged everywhere it was asked: vLLM logged FP8 weights and KV; the trainer's GEMMs ran as cuBLAS `qqtst`
  (quantised) kernels (56-82% of fwd+bwd GPU time in the layer bench).

<a id="q1"></a>
### Q1. Rollouts with FP8 weights and KV cache

> **Result:** at RL batch sizes the FP8 KV cache gives 1.48x and FP8 weights only 1.08x. [Finding 9](#f9).

vLLM directly, 32 math prompts x 8 samples (256 sequences, the RL batch shape), output tok/s:

| cap | bf16 | FP8 weights | FP8 KV | both | model (both) |
|---|---|---|---|---|---|
| 4k (Qwen3-4B) | 8,344 | 9,019 (**1.08x**) | 12,324 (**1.48x**) | 12,460 (**1.49x**) | 2.10x |
| 16k | 4,994 | - | 6,713 (1.34x) | 6,618 (1.33x) | 1.95x (expected KV sizing) |

In the loop (synchronous, generation stage): `qs-bf16` 121.1 s -> `qs-w8t8` 114.9 s (FP8 weights, 1.05x) -> `qs-all8`
78.4 s (+ FP8 KV, 1.47x; 1.54x overall), the same split as vLLM. At this batch the decode step reads ~3x more KV than
weights, so halving the weights saves ~10%; FP8 KV halves the dominant term but not the per-step overheads. The
model's 1-byte KV and 2x compute together predict 2.10x.

<a id="q2"></a>
### Q2. FP8 training against model width (`analyse.py fp8width`)

> **Result:** 1.34-1.54x at 32B-405B width, but slower than bf16 in the 4B loop. [Finding 9](#f9).

Layer bench (`fp8_width.sh`, 4 layers, one GPU), FP8 speed-up over bf16, forward (log-prob pass) / fwd+bwd:

| layers | hidden | blockwise (NeMo), 4k | tensorwise, 4k | blockwise, 16k |
|---|---|---|---|---|
| Qwen3-4B | 2,560 | 0.58x / 1.13x | 0.57x / 1.24x | 1.24x / 1.21x |
| Qwen3-32B | 5,120 | 1.42x / 1.34x | 1.36x / 1.51x | 1.42x / 1.32x |
| Llama 3.1 70B | 8,192 | 1.43x / 1.34x | 1.61x / 1.54x | 1.52x / 1.39x |
| Llama 3.1 405B, one TP8 rank | 16,384 | 1.40x / 1.37x | 1.54x / 1.54x | 1.46x / 1.35x |
| DeepSeek-V3 MoE slice | 7,168 | 1.17x / 1.15x | - | - |
| Qwen3-30B-A3B MoE slice | 2,048 | 0.81x / 0.80x | - | - |

- **At 32B-405B width FP8 training is 1.34-1.39x with NeMo's blockwise recipe and 1.51-1.54x with per-tensor
  scaling**, flat from 32B up. The GEMMs themselves speed up ~1.6x (405B rank: 55.6 -> 34.8 ms); quantise /
  cast-transpose kernels and the unchanged attention, norms and elementwise work cap the total.
- **Narrow layers lose:** at 4B width the extra quantisation kernels cost more than the GEMMs save in the forward
  pass (0.58x), and the narrow MoE slice, already host-bound ([§C4](#c4)), gets slower (0.80x). The DeepSeek-V3 slice gains
  1.15x (its expert GEMMs are small per rank).
- **In the 4B RL loop the FP8 trainer is slower:** log-prob + training 93.5 -> 101.7 s (`qb-t8`, 0.92x) and 96.1 ->
  106.6 / 108.4 s (sync, 0.90 / 0.89x); log-prob 0.76-0.79x, training 0.92-0.94x. Consistent with the 4B layer row
  (full activation recompute adds another FP8 forward per step).

<a id="q3"></a>
### Q3. FP8 end to end, and what NeMo's FP8 KV costs

> **Result:** no gain end to end at 4B, because NeMo recomputes KV scales every step; 1.16x without that. [Finding 9](#f9).

| run | mode | FP8 | step (s) | generation | log-prob + train | other | model |
|---|---|---|---|---|---|---|---|
| qb-bf16 | async | - | 115.6 | (rollout-bound) | 93.5 | | 114.5 |
| qb-w8 | async | weights | 110.8 (1.04x) | | 92.7 | | 100.5 |
| qb-t8 | async | trainer | 115.8 | | 101.7 | | 114.5 |
| qb-w8t8 | async | weights + trainer | 117.5 | | 106.4 | | 100.5 |
| qs-bf16 | sync | - | 218.5 | 121.1 | 96.1 | | 207 |
| qs-w8t8 | sync | weights + trainer | 223.2 | 114.9 | 106.6 | | 147 |
| qs-all8 | sync | weights + KV + trainer | 217.9 (1.00x) | 78.4 | 108.4 | KV-scale recalibration 29.4 | 102 |

- **Full FP8 in NeMo-RL gives nothing end to end at 4B** (218.5 -> 217.9 s; model 2.03x): generation saves 43 s, the
  FP8 trainer costs 12 s, and NeMo's FP8 KV path spends 29.4 s per step recomputing KV scales with the trainer
  (`timing/train/recompute_kv_scales`, about one log-prob pass; also why it is barred from async rollouts). Without
  the recalibration (vLLM's dynamic or unit scales, as an evader running vLLM directly would use): 188.5 s, 1.16x.
- **Learning-side cost (not a speed term):** train / rollout mismatch rises from KL 0.0007 (bf16) to 0.006 (FP8
  trainer), 0.010 (FP8 rollout weights) and 0.015 (all FP8), with importance-sampling correction on. Rewards and
  lengths are unchanged over these 10 steps and no sequences were masked; convergence is not measured.
- Weight sync 0.15 -> 0.37-0.57 s with FP8 rollouts (re-quantised on load). GPU power falls with FP8 at the same
  work: 363 -> 310-319 W mean (sync), 517 -> 481-508 W (async).

<a id="q4"></a>
### Q4. KV sizing at natural response lengths

> **Result:** throughput is 0.75-0.82 of expected sizing. Peak sizing is up to 2.6x pessimistic when the cap is far above
> the lengths. [Finding 5](#f5).

| model | cap | E[R] | cv | max | censored | tok/s | meas / peak sizing | meas / expected |
|---|---|---|---|---|---|---|---|---|
| Qwen3-4B | 4k | 3,179 | 0.27 | 4,041 | 34% | 8,344 | 1.03 | 0.99 |
| Qwen3-4B | 16k | 3,891 | 0.56 | 16,329 | 0.4% | 4,994 | 1.22 | 0.82 |
| Qwen3-4B | 32k | 3,807 | 0.53 | 15,604 | 0% | 5,096 | 1.77 | 0.80 |
| Qwen3-8B | 16k | 4,062 | 0.51 | 12,367 | 0% | 4,361 | 1.68 | 0.82 |
| Qwen3-8B | 32k | 3,996 | 0.48 | 14,024 | 0% | 4,116 | 2.59 | 0.75 |

- **Paged KV behaves like expected sizing, at ~0.75-0.82 of it, and peak sizing is badly pessimistic at long
  caps** (up to 2.6x at 32k). Measured lengths are free of the cap here: E[R] ~3.8-4.1k with cv ~0.5 and tails to
  ~16k, so a 32k cap reserves far more than is used. The ~0.8 includes the batch tail (one batch ends at its longest
  sample, ~4x E[R]), which the model doesn't charge.
- **The rising peak-sizing ratio is the prediction falling, not the engine speeding up.** For 8B, 16k -> 32k
  leaves lengths unchanged (4,062 -> 3,996, none censored) and measured throughput falls 5.6%, while the peak-sizing
  prediction falls ~39% as the unused cap headroom grows (ratio 1.68 -> 2.59). Bracket with both rules; don't fold a
  0.8 multiplier into either.

<a id="q5"></a>
### Q5. What the paper should use for FP8

> **Result:** ~1.5x as the central value and 2x as the upper bound. [Finding 9](#f9).

| stage | model | measured at 4B | measured / extrapolated at frontier width |
|---|---|---|---|
| rollout, weight-read-bound (small batch, 405B TP16) | 2x | 1.12x in the loop ([§K2](#k2)) | 1.3-1.5x ([§C2](#c2) fit; less as the cross-node all-reduce grows) |
| rollout, KV-read-bound (RL batches) | 2.1x (1-byte KV + 2x compute) | 1.49x (vLLM), 1.54x in the loop | ~1.3-1.5x (KV halving; unmeasured at 405B) |
| training | 2x | 0.88-0.92x in the loop | 1.34-1.39x (NeMo recipe), 1.51-1.54x (per-tensor) |
| end to end | ~2x | 1.00x (NeMo), 1.16x without its KV recalibration | ~1.35-1.55x |

At frontier width every stage lands at ~1.35-1.55x, three independent ways (decode fit, KV in vLLM, training layer
bench). 2x is the hardware peak ratio, not what any stage achieves. **Decision (2026-12-17): the paper keeps 2x
as the upper bound and uses ~1.5x as the measured central value.** `model.py` is unchanged (its FP8 multipliers
stay at the 2x bound). On the ceiling (k = 2), FP8 alone gives 4.31-5.04e26 at measured decode, on the full stock. The
paper's 5.21e26 needs speculative decoding as well (`analyse.py ceiling`).

---

<a id="changes"></a>
# What this changes in the model and the paper

**Applied to the model**

| item | before | now |
|---|---|---|
| staleness | max(rollout / k, update, broadcast), with k = 1 fully overlapped | the version chain; full overlap at k = 2, the paper's default ([finding 10](#f10); done 2026-12-18) |
| MoE expert reads | one token's active experts per decode step | the experts read by the whole batch ([finding 6](#f6)). Still ~1.2-1.6x pessimistic in the vLLM sweep at 4k-16k outputs |

**Handled as a sensitivity range, with the default unchanged**

| item | default | measured | effect at k = 2 |
|---|---|---|---|
| link goodput | the full nominal link; the paper doesn't vary it, since it acts on broadcasts like lower weight compression, which it does | not measured here; 0.72-0.88 in AuroraRL, ~0.7 in INTELLECT-2 | **the only item that lowers the headline:** 2.02-2.29e26, below Grok-4 scale |
| single-sequence decoding, 405B at TP16 | 17.8 ms per token | ~25 ms, or 30-35 ms if all-reduces across servers cost 2-3x: 0.5-0.8x the speed ([finding 7](#f7)) | ceiling unchanged; Grok-4 scale needs 181-450k GPUs instead of 105k |
| speculative decoding | not used | 2.1-2.4x at batch 1, 1.9x at batch 8 ([finding 8](#f8)) | cancels the GPUs that slow decoding adds |
| FP8 | not used (2x compute if turned on) | ~1.35-1.55x per stage at frontier width ([finding 9](#f9)): decoding 1.06-1.3x and KV cache 1.48x in small models, training 1.34-1.54x | 4.31-5.04e26 at measured decoding, against 5.21e26 as modelled |
| average power | 700 W per GPU | 40-86% of that ([finding 13](#f13)) | ~660-820 H100s per MW, not ~600 |

**Kept by design**

| item | model | measured | why |
|---|---|---|---|
| trainer MFU, dense | 0.40 | 0.34-0.43; 0.29 for `d14b` | deliberately optimistic, and not a simple function of TP. It moves GPU counts, never the ceiling |
| trainer MFU, MoE | 0.40 | 0.13 for Qwen3-30B-A3B; large MoE layers at 0.84-0.90 of dense | the loss belongs to narrow layers, so a blanket MoE cut would be wrong ([finding 12](#f12)) |
| KV sizing | peak | between peak and expected; ~0.75-0.82 of expected at natural lengths ([§Q4](#q4)) | conservative. Reporting both sizings as a range is safer than scaling either ([§Q4](#q4)) |

**Optional refinements, not made**

| item | model | measured | possible change |
|---|---|---|---|
| decode communication | none | 7-17 µs per all-reduce, rising with TP, + ~0.8 ms per token | a per-layer term, if results that depend on TP are reported |
| generation waves | whole waves | continuous batching | smooth the rounding: `m30-3n` jumps from 158 to 192 s on one KV slot |
| inference MFU, compute-bound | 0.30 | ~0.32-0.38 | ~0.35 |
| bandwidth efficiency, memory-bound | 0.85 | ~0.72-0.82 for a single wave | ~0.78 |
| MoE host overhead | none | ~8 ms per layer per micro-batch | `t_layer = max(t_gpu, n_micro x ~8 ms)` |
| trainer fixed cost | none | ~2 s per update + ~1 s per step (4B, one GPU) | negligible at the paper's step sizes |
| weight sync on one node | bandwidth only | ~0.2-1 s fixed | a fixed latency |

**For the feasibility and countermeasures sections**
- **The ceiling rests on the broadcast.** The evader's ways around it are compression and staleness, so those are the
  assumptions to defend.
- **State the headline with its maximum staleness (k = 2).** A strict one-step lag gives 2.47e26, on the whole stock.
- **The decode range is extrapolated:** measurements stop at TP8, and the paper's nodes use TP16. The paper's sensitivity
  range (0.5-1x) covers it.
- **FP8 is a modest evader lever.** HBM capacity and bandwidth stay the binding inference resources.
- **Power-based detection should assume ~50-85% of rated GPU power** for RL workloads, depending on layout. Unbalanced,
  synchronous and small-batch runs went down to 40%.

<a id="caveats"></a>
# Caveats

- **Multi-node coverage is one cluster:** 2-4 nodes on InfiniBand, with 6 steps kept per run (4 for the TCP run). TP16 decoding
  across nodes was not measured, so its cost in [§C2](#c2) is a range, not a measurement.
- **Capped lengths:** around 60% of responses in the 4k runs hit the cap. The model is evaluated at the measured lengths, so
  step-time accuracy is unaffected, but the length distribution is unrealistic.
- **`d14b` changes three things relative to `d8b`:** TP degree, model size and checkpointing.
- **The decode sweeps use random prompts** (`vllm bench throughput`). The RL runs are the in-loop check ([§B4](#b4)).
- **The session A overnight RL data is indirect:** no step finished, and the lengths are assumed.

<a id="next"></a>
# What is left to run

Ranked by what each would change in the paper. At k = 2 the broadcast sets the ceiling and decoding sets the GPU count
([finding 14](#f14)). Costs assume ~$4.39 per H100-hour (~$4.79 on clusters) plus ~1 h of setup.

| # | experiment | what it settles | cost | value |
|---|---|---|---|---|
| 1 | **Weight broadcast over a real WAN:** two pods in different regions, 100+ GB, one stream against several, sustained for hours | link goodput, which decides whether the headline clears Grok-4 scale (needs > ~0.96) | <$20 | high, but published runs already bound it (0.7-0.88), so the paper's 4-80x weight compression range covers it |
| 2 | **Decoding across two nodes:** small-message `nccl-tests` all-reduce at TP8 and TP16, then 70B bf16 (or 405B FP8) at both, batch 1-16, with and without EAGLE-3; log power | GPUs for Grok-4 scale: 189k or 450k rests on the cross-node all-reduce cost, now an extrapolation ([finding 7](#f7)) | ~$150-250 | medium-high: GPU counts, not the ceiling |
| 3 | **The version chain with a large broadcast:** `ks1` / `ks2` with a 5-10 s delay in the weight sync, plus one prompt x 4-8 samples at a 16k cap with max age 1 / 2 / 4 / 8 | the chain where the broadcast matters (≤1.2 s so far), and the gain beyond k = 2.5 | ~$15-30 | medium: the term behind the k = 2 label and the k sweep |
| 4 | **Speculative decoding as the policy drifts:** a `ks`-style loop for ~200-300 steps with the draft frozen, logging acceptance at batch 1 / 8 / 16 (fix vLLM's metric names first, [§K3](#k3)) | whether the 2x survives RL without training the draft online | ~$20-40 | low-medium: one sensitivity row |
| 5 | **MoE communication:** the expert all-to-all and pipeline cost | the ~1.5x between the [§C4](#c4) bench and session C | ~$100 | low: GPU counts, not ceilings |
| 6a | **`d14b` with TP communication overlap** | the trainer's TP trend ([finding 3](#f3)) | ~$50 | low |
| 6b | **A long-response run:** 16-32k cap, natural lengths, max age 2, batches filled by whichever responses finish first against NeMo's fixed-prompt batches, ideally in a second framework (prime-rl); log each response's start and finish version, and any discards | whether the step follows the mean response length (as the paper assumes) or the longest (as in every NeMo run here), and the version lag or discards that costs | ~$50, plus setup for a second framework | medium: tests the streaming assumption behind the ceiling |

On item 1: the simulator already computes the broadcast as volume / bandwidth. A real WAN adds the achieved fraction of the
nominal link (TCP over long round trips, stream count, loss), which can only be measured, or bounded from published runs.

**Not run, by decision:** the learning cost of staleness (reward against max age over hundreds of steps), which the paper's
literature review covers; `s4b-g5`, because the split curve is reproduced on both sides of it; and session D (H200).

## Notes on the analysis

- **`l8b`'s registered prediction (479 s) differs from the current one (545 s)** because of the assumed length spread,
  not a code change: registration assumed cv 0.35 and the run had 0.77. The current code gives 466 s at cv 0.35, within
  the interpolation error of the registered grid.
- **Peak sizing gets slower as lengths vary more** (466 -> 546 s for cv 0.35 -> 0.77), while the measured engine pulls
  ahead of the model ([§B4](#b4), [§Q4](#q4)). This is another reason to show both sizings for dense models.
- **`analyse.py summary` reports medians,** so its `ks*` ratios differ from [§K1](#k1)'s means.
