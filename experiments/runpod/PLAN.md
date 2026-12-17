# RunPod profiling plan: measured RL steps vs the model

The plan and the reasons behind each run, extended as sessions were added (the MoE layer benchmarks and
session K came out of session C's results). What was run and found: `RESULTS.md`. Step-by-step instructions: `README.md`.
Run list: `python experiments/runpod/runs.py list`. Predicted step times and cost: `python experiments/runpod/analyse.py plan`.

## Goal

Run a few real RL steps on an optimised stack (NeMo-RL v0.8.0: Megatron trainer + vLLM rollout, disaggregated,
async 1-step-off) on 2–32 H100s, log per-stage times, and score them stage by stage against `model.py`. The
published anchors all have unpublished inputs (E[R], TP, cv); here every input is known, so a residual is model
error, not input error. Each run's prediction is pre-registered (`analyse.py predict`, with a hash of the model
code) before any GPU time is bought.

| Measurement | Model term / open question |
|---|---|
| vLLM throughput vs concurrency and fixed output length (E1a) | `t_dec_mem`/`t_dec_comp` roofline, `bw_eff`, KV capacity `seq_par`, peak vs expected KV provisioning, **MoE decode fix** |
| **Dense size sweep** 4B → 8B → 14B → 32B, same batch | how each stage scales with N; trainer MFU per size (the 0.85 clean-RL haircut) |
| Trainer time vs parallel degree / nodes (d8b vs d8b-2n, m30-3n vs m30-4n) | `penalty_para` (gap A-ii) |
| Refit time; NVLink vs InfiniBand vs TCP (m30-4n-tcp) | `t_broadcast`, effective network bandwidth |
| Step time vs gen:train split (4B: 2:6, 4:4, 6:2, 7:1) | the solver's optimal split |
| 16k long-context leg (l8b) | quadratic attention/KV terms, E[R²], the A-vii length tail |
| GPU board power (1 Hz `nvidia-smi`) | half of the A-viii facility power factor |
| Exact NeMo recipe (m30-4n) | three-way: NeMo published 111 s ↔ our run ↔ model (pre-registered 96 s) |
| Batch-1 to 8 decode latency, TP1-TP8, bf16 vs FP8 (session C node 3, `pod/latency_sweep.sh`) | small-batch decode: weight reads + per-layer TP all-reduce latency (the 405B TP16 ceiling term) |
| MoE vs dense layer efficiency on one GPU (`pod/moe_layer_bench.py`, `moe_bench.sh`, `moe_width.sh`) | where the MoE trainer loses efficiency (0.13 in m30-4n): host overhead vs GEMM shape vs memory; CUDA graphs; Qwen3-235B / DeepSeek-V3 width |
| Step time vs max trajectory age, small vs full generator (`ks1-8`, `kb1/4`) | `k_rollout` dividing the rollout; does age 1 already overlap two batches |
| NeMo FP8 rollout in the loop (`ks1-fp8`, `kb1-fp8`) | `tput_mult_inf` / `b_weights_inf` for FP8 in both regimes, incl. the refit cost |
| Speculative decoding (n-gram, EAGLE-3) on real math prompts at temperature 1 | evader lever on small-batch decode, not in the model |
| Rollouts at natural lengths, 16k / 32k caps (4B, 8B) | where paged KV sits between peak and expected sizing; real length distribution |

## Runs

| Session | Hardware | Runs | What |
|---|---|---|---|
| A | 2× H100 SXM pod | `e0a`, `e0b`, decode sweep | smoke tests, all setup debugging, model downloads, E1a |
| B | 8× H100 SXM pod | `d8b` first, then `d4b d14b s4b-g2 s4b-g6 s4b-g7 l8b` | dense sweep, split sweep, long context |
| C | 4× 8 H100 Instant Cluster | `m30-4n d32b-4n m30-4n-tcp`, then `m30-3n d8b-2n` with node 3 on batch-1 decode latency (TP4/TP8, 32B + 72B); unattended via `pod/cluster_night.sh` | NeMo reproduction, MoE, dense 32B, node scaling, TCP, decode latency |
| MoE bench | 1× H100 SXM pod | `pod/moe_bench.sh`, `pod/moe_width.sh` (no RL) | MoE layer efficiency: host overhead, CUDA graphs, model width |
| K | 2× H100 SXM pod, unattended (`pod/night_k.sh`) | `ks1 ks2 ks4 ks8 ks1-fp8 kb1 kb4 kb1-fp8 ks1-r`, then the latency sweep (fixed, speculative decoding, natural lengths) | rollout staleness, in-loop FP8, speculative decoding, KV sizing at natural lengths |
| D (optional) | 8× H200 pod | `d8b-h200` + decode | GPU family: HBM-bandwidth scaling |

Session A's overnight queue (`o-*`: batch, FP8 and trajectory-age runs on Qwen3-1.7B) completed no steps (RESULTS
§A4); session K re-asks its staleness and FP8 questions on session B's proven trainer path.

Why the MoE runs are all multi-node: Qwen3-30B-A3B's trainer needs the recipe's 16 GPUs (EP8 × PP2); 8 H100s
can't hold its weights + fp32 grads + Adam. A single node is dense-only. The 3-node MoE run keeps the recipe's
trainer and halves the generation pool, so with m30-4n it isolates rollout scaling.

Protocol: 12 steps per run (session C: 8, the window NeMo averages for its published table; 6 for the TCP run); steps 1–2 discarded (compile, CUDA graphs, cache warm-up); median
and IQR of the rest per stage; validation and checkpointing off; fixed recipe seed. Container tag, NeMo commit,
driver, package versions and GPU SKU recorded per run (`env.txt`).

## What each test actually runs

### E1a decode sweep (`pod/decode_sweep.sh`, all four at once: `pod/decode_all.sh`)

Pure inference, no RL: it isolates the rollout stage. Each config is one `vllm bench throughput` call:

- **Engine:** vLLM's offline engine in one process on 1 GPU (TP 1) or 2 GPUs (TP 2 for 32B). There is no HTTP server, so
  no network or tokenisation overhead. Every config starts a fresh process: it loads the weights from the volume,
  reserves 90% of GPU memory (vLLM's default `gpu_memory_utilization`), fills what the weights leave with paged
  KV-cache blocks, and captures CUDA graphs. That set-up (~1–4 min) is **not** in the measured time.
- **Workload:** N prompts of exactly 512 **random** token ids (the `random` dataset: content is meaningless,
  only the shape matters), all submitted at once. Every request is forced to generate exactly OUT tokens
  (`ignore_eos`), so the output length is known exactly, unlike RL, where E[R] has to be measured.
- **What vLLM does with it:** continuous batching. The scheduler admits as many sequences as the KV cache holds,
  mixes their prefills into decode steps (chunked prefill), and admits the next prompt as soon as one finishes.
  If the cache fills mid-generation it pre-empts a sequence and recomputes it later. Prefix caching is on but
  idle (random prompts share no prefixes).
- **Measured:** `elapsed_time` (wall clock of generating the whole set, prefill included), saved to
  `runs/decode/<model>_tp<TP>_out<OUT>_n<N>.json`. Reported as output tokens/s = N × OUT / elapsed.

The grid, 8 configs per model (OUT : N):

| axis | values | what it moves |
|---|---|---|
| concurrency N | 64, 256, 1024 | Weights are read once per decode step and shared by every sequence in the batch. Low N → **memory-bound** (time ≈ weight + KV bytes / HBM bandwidth); high N → **compute-bound** (time ≈ FLOPs / tensor-core throughput). Once N exceeds what the KV cache holds, the extra prompts run in further **waves** |
| output length OUT | 1k, 4k, 16k | KV bytes read and attention FLOPs per step grow with context; KV per sequence grows, so fewer sequences fit at once. 16k × 64 is **KV-capacity-limited** (~20–50 concurrent) |
| model | 8B, 14B, 32B dense; 30B-A3B MoE | Dense sizes scale the weight bytes per step. The MoE has 30.5B weights but ~3.3B active per token, and a batch of tokens touches many different experts, so its read per step lies between the two: the **MoE expert-touch correction** (`ModelSpec.decode_read_params`) is tested here and nowhere cleaner |
| TP | 1, 2 (32B) | two GPUs pooling bandwidth and memory for one engine |

**Model side** (`analyse.py decode`): the same workload as a one-replica scenario (N prompts, G = 1, prompt 512,
E[R] = OUT, cv = 0, no prefix caching), run through `model.rollout_terms`. That gives concurrency (`seq_par`)
from free HBM ÷ KV per sequence, the number of waves, and per-wave decode time = max(memory, compute) plus
attention and prefill. Reported under both KV provisioning rules ("peak": every slot sized for the full
context; "expected": for the mean in-flight context), since vLLM's paged allocation sits between them. The ratio
measured / predicted in each regime reads out the achieved bandwidth efficiency (memory-bound, assumed 0.85)
and inference MFU (compute-bound, assumed 0.30).

### RL runs (E0b, E1, E2, E3: `pod/run_rl.sh <id>`)

Each run is NeMo-RL's `examples/run_grpo.py` on a v0.8.0 recipe, with `runs.py`'s overrides applied (checked
against the recipe by `nemo_cfg.py` before launch), for 12 GRPO steps. Validation, checkpointing and W&B are
off; learning itself is irrelevant (the learning rate is tiny), only the timing.

One **async** step (every scored run; e0a is the colocated exception):
1. **Generation pool** (vLLM on its own GPUs, `gen_gpus`): keeps generating G samples for each of P prompts from
   the recipe's math dataset, at temperature 1, up to `max_seq`, on weights at most one step old
   (`max_trajectory_age_steps = 1`). A rule-based math verifier scores each sample. Finished groups go to a buffer.
2. **Trainer** (Megatron, the remaining GPUs): takes one batch of P × G trajectories, computes old-policy and
   reference-policy log-probs (two forward passes), computes GRPO advantages within each group, then runs
   `P·G / train_gbs` optimiser steps.
3. **Weight sync:** the new weights go to the generation pool over NCCL (NVLink within a node, InfiniBand across
   nodes) as an in-flight update, so generation doesn't stop for it.

The step time is the trainer's loop. Generation overlaps it: a step is update-bound if the generator has to
pause (it is a step ahead), and rollout-bound if the trainer waits for data.

**What is logged and how it maps to the model's stages:**

| model stage | NeMo metric |
|---|---|
| step | `timing/train/total_step_time` |
| rollout | `train/trajectory_duration_s/max`: the batch's slowest trajectory, a lower bound if the batch needed more than one wave (async NeMo logs no generation duration; colocated runs log `timing/train/generation`) |
| update | `policy_and_reference_logprobs` + `policy_training` |
| broadcast | `timing/train/weight_sync` (async) / `prepare_for_generation/total` (colocated) |
| which side waited | `timing/train/exposed_generation` (the trainer's wait for rollouts) |
| E[R], cv, prompt length, at-cap share | every sample, from NeMo's per-step rollout dumps (`pod/extract_lengths.py`) |
| power, utilisation, memory | `nvidia-smi` at 1 Hz on every GPU (`gpu_<host>.csv`) |

`analyse.py compare` then runs the model on the same scenario **at the measured lengths**, so any remaining
mismatch is the model's timing physics, not a wrong length guess.

## Cost (actual, updated 2026-12-17)

Prices: H100 SXM on Secure Cloud (required for network volumes) **$4.39 per GPU-hour** (RunPod API, `gpuTypes`
`securePrice`, 2026-12-17); Instant Cluster H100 SXM **$4.79 per GPU-hour** (RunPod pricing page as reported by
a third-party tracker, 2026-11; the API does not list cluster prices); H200 SXM $5.29. Billing per second from
deploy to stop/terminate. Each pod/cluster counts **1 h of setup before its first logged activity** (first
pasted pod output or run start, whichever is earlier); the end is the logged stop, or the last logged activity
where no stop was logged. Times UTC.

| attempt | hardware | billed span | hours | GPU-h | cost |
|---|---|---|---|---|---|
| A1 | 1x H100 pod (first datacenter; abandoned when GPUs ran out) | 12-14 18:14 - 21:15 | 3.0 | 3 | $13 |
| A2 | 2x H100 pod: `e0b`, decode sweep, overnight `o-*` (stopped 07:00), restart to download | 12-14 21:11 - 12-15 07:51 (stopped 07:00-07:13) | 10.5 | 21 | $92 |
| B | 8x H100 pod: `d8b` ... `s4b-g2` | 12-15 08:38 - 21:55 | 13.3 | 106 | $466 |
| C | 4x8 H100 Instant Cluster: setup failures and relaunches from 23:15, queue 01:25 - 04:15 | 12-16 22:01 - 12-17 04:20 | 6.3 | 202 | $969 |
| MoE bench | 1x H100 pod: session C download, `moe_bench`, `moe_width` | 12-17 06:12 - 08:50 | 2.6 | 3 | $12 |
| K | 2x H100 pod (projected: queue ~8-10 h from ~10:00) | 12-17 08:31 - ~18:30-20:00 | 10-11.5 | 20-23 | $88-101 |
| **Total GPU** | | | | **~355** | **~$1.64k** |
| Network volumes | $0.07 per GB-month; ~300-650 GB per volume, 3-4 volumes over ~4 days | | | | ~$10-20 |
| D (optional, not run) | 8x H200: ~2 h runs + 1 h setup | | 3 | 24 | ~$130 |

Uncertain: whether the cluster's self-termination (`terminate_self.sh`) ended billing at ~04:20. If it ran until
results were fetched (~06:45), session C costs ~$370 more (~$1.34k). Check the RunPod billing page. Volumes keep
billing until deleted: delete the first-datacenter volume (A1) and any other volume no longer used.

Earlier estimates in this file and the runbook assumed ~$2.4-3 per GPU-hour and no setup time; the actual rate
is ~1.5-2x that, and setup/debugging added 1-2 h per attempt (2+ h on the cluster).

Decision points: after A (stack works, tags parse) before buying B; after `d8b` in B (within ~2× of the
prediction, memory fits) before queueing the rest; after B before buying C.

## Analysis outputs

`analyse.py compare <id>` writes `runs/<id>/compare.json`: measured vs predicted per stage (current model, and the
pre-registered curve interpolated at the measured E[R]; MoE runs also without the MoE fix), tok/s/GPU, implied
trainer MFU, rollout scale factor, refit bandwidth, GPU power. `decode`, `split` and `summary` aggregate.
`latency`, `stages`, `moebench` and `moewidth` cover the decode-latency, per-stage and MoE layer results. Write-up:
`RESULTS.md`.
