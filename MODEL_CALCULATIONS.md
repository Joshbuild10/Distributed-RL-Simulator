# Distributed RL Roofline Model — Full Calculations

The plain-text companion to the paper's appendix (`paper/appendix_model.tex`). Every equation below is
what the code computes (`model.py` for one RL step, `feasibility/` for the solver), in the paper's
notation, with the code identifier alongside so a reader can check one against the other. `ceil`,
`floor`, `max`, `min` are the usual functions.

Units throughout: time in **seconds**, memory and traffic in **bytes**, compute in **FLOP**, bandwidth in
**bytes/s**. Hardware rates are **per node** unless subscripted `_gpu`, and **effective**: peak times the
fraction achieved in practice.
```
F_tr   = u_tr  * F_tr^pk          (code: flops * mfu)
F_inf  = u_inf * F_inf^pk
BW_HBM = η_bw  * BW_HBM^pk        (code: bw * bw_eff)
```

## Notation

`T_x` is always a **time**; a bare `T` is the run's window. Sequence lengths are `P` (prompt) and `R`
(response).

| Symbol | Meaning | Code |
|---|---|---|
| `N_tot`, `N_act` | Total params; params active per token (decoder layers only) | `p_total`, `p_active` |
| `N_head` | Unembedding params = `D * V` | `p_head` |
| `M_tot`, `M_act` | Weight bytes, `b_w * N_tot` and `b_w * N_act` | `mem_weights_inf` (= `M_tot`) |
| `M_dec(s̄)` | Weight bytes read per decode step with `s̄` sequences in flight: `b_w * min(N_act + N_head, N_tot)` for dense; MoE adds the experts the batch touches (§3) | `mem_weights_decode` |
| `L`, `D`, `V` | Layers; hidden dimension; vocabulary | `n_layers`, `d_model`, `vocab` |
| `n_q`, `n_kv`, `d_h` | Query heads; KV heads; head dimension | `n_q_heads`, `n_kv_heads`, `head_dim` |
| `A`, `A_dec` | Attention coefficient `n_q * L * D_att / 2`, for prefill/training and for decode (`= n_q * d_h * L` for MHA) | `attn_coef`, `attn_coef_decode` |
| `D_att` | Per-head score + value width: `2 d_h` for MHA/GQA; MLA `d_k + d_r + d_v` (naive, prefill/training) and `2 r_kv + d_r` (absorbed, decode) | `attn_dim`, `attn_dim_decode` |
| `r_kv`, `d_r`, `d_k`, `d_v` | MLA: cached latent width; shared RoPE key width; per-head key and value widths | `kv_lora_rank`, `qk_rope_dim`, `qk_nope_dim`, `v_head_dim` |
| `P` | Mean prompt (prefill) length | `prompt_len` |
| `R` | Mean response length, `E[R]` | `response_len_mean` |
| `c_v`, `E[R^2]` | Coefficient of variation of `R`; second moment `R^2 * (1 + c_v^2)` | `response_len_cv`, `er2` |
| `L̄` | Mean context a decoded token attends over, `P + E[R^2] / (2R)` | (inside `vol_kv`) |
| `R_max` | Maximum response length (provisioned KV cache) | `max_response_len` |
| `G` | Responses per prompt (group size) | `responses_per_prompt` |
| `B` | Rollout batch = `prompts_per_batch * G` | `size_batch` |
| `ω` | Oversampling ratio (rollouts generated / rollouts trained on) | `oversample_ratio()` |
| `k_b`, `k_r` | Broadcast interval (steps between weight syncs; 0 = on-policy); rollout pipelining depth (batches in generation at once) | `k_broadcast`, `k_rollout` |
| `k` | Maximum staleness of a trained response; unless set, `k = 2 k_b + k_r - 1` (full overlap, §1) | `staleness`, `AlgoSpec.max_lag` |
| `b_x` | Bytes per element: `b_w` served/broadcast weights, `b_w,tr` trainer weights, `b_g` grads, `b_opt` optimiser, `b_kv` KV | `b_weights_inf`, `b_weights_train`, `b_grads`, `b_optimiser`, `b_kv` |
| `n_tr`, `n_inf` | Trainer / inference **node** counts | `train_hw.n_nodes`, `inf_hw.n_nodes` |
| `g_tr`, `g_inf` | GPUs per trainer / inference node | `gpus_per_node` |
| `t` | Inference nodes per tensor-parallel serving group | `inf_tp` |
| `F_tr`, `F_inf` | Effective node FLOP/s (`u * F^pk`) | `flops * mfu` |
| `u_tr`, `u_inf` | Achieved fraction of peak compute (MFU) | `mfu` |
| `BW_HBM` | Effective HBM bandwidth of one inference node (`η_bw * BW^pk`, `η_bw = 0.85`) | `bw * bw_eff` |
| `HBM_tr`, `HBM_inf`, `HBM_gpu` | HBM capacity of a trainer node, an inference node, one GPU | `node_hbm`, `hbm_gb` |
| `BW_WAN`, `ℓ` | WAN bandwidth; WAN latency | `net.bandwidth`, `net.latency` |
| `c`, `c_g` | Compression of the weight broadcast; of the gradient all-reduce | `compression`, `grad_compression` |
| `C_RL` | Target RL compute budget for the whole run | `target_c_rl` |

## 1. Step and run time

```
T_step = max(T_roll / k_r + T_ver,  T_upd,  T_bc / k_b,  T_chain)     k_b >= 1  (off-policy, overlapped)
T_step = T_roll + T_ver + T_upd + T_bc                                k_b = 0   (on-policy, serial)
T_chain = (T_bc + T_roll + T_ver + T_upd) / (k + 2 - k_b)
T_run  = N_steps * T_step
```
- `T_roll` is the time to generate all `k_r` batches in flight (§3), so one batch completes every
  `T_roll / k_r`. `T_bc` is one full broadcast (§5), shared by `k_b` steps. **In the code** both divisions
  happen inside the stage functions: `RolloutTerms.t_rollout` is already `T_roll / k_r`, and
  `broadcast_time` already returns `T_bc / max(k_b, 1)`.
- `T_ver` is not divided by `k_r`: pipelining adds no verifier capacity.
- `T_chain` is the version chain. Stages overlap across *different* versions, but one version's weights must be
  broadcast, generated on and trained on in that order, within the staleness budget. At `k_b = 1` that is three
  stages in `k + 1` steps. At `k_b > 1` a version serves `k_b` batches, and the last one waits `k_b - 1` steps for
  its turn, hence `k + 2 - k_b` (never too fast; a few % slow on average below full overlap).
- **Full overlap** needs `k_b` steps to deliver, up to `k_b - 1` waiting, `k_r` generating and 1 updating: `2 k_b + k_r`
  steps, or `k = 2 k_b + k_r - 1`. `T_chain` never binds there, so the step is the max of the stages. At the default
  `k_b = k_r = 1` this is `k = 2`.
- Bottleneck = the stage with the largest time, or "version chain" when `T_chain` exceeds them all. At `k_b = 0` it
  is still reported, but every stage adds.
- `N_steps` comes from the dataset when simulating a published run:
  `N_steps = ceil(N_prompts / prompts_per_batch) * N_epochs`. In the feasibility study it comes from
  the compute budget instead: `N_steps = C_RL / C_step` (§7).
- Policy age = the maximum staleness `k`, counted from the version a response started on to the version it trains.
  This is the quantity papers bound (AReaL's staleness `η`, prime-rl's `max_staleness`). Lengths are means, so it
  is the staleness of a mean-length response; longer ones can be older. Its sample-efficiency cost is **not**
  modelled, so a larger `k` only ever helps (gap A-vi). `solver.best_lag_split(cfg, k)` tries the `(k_r, k_b)`
  splits of that staleness and keeps the fastest step.

## 2. Update

```
T_upd  = max(T_comp, T_sync)                          (T_sync = 0 for a co-located trainer, §5)
T_comp = C_upd / (n_tr * F_tr * tput_mult_train * Penalty_para)
C_upd  = (3 + r_act + r_old) * (C_layers + C_attn)    (the bracket is one forward pass over the batch)
```
- `tput_mult_train` (precision throughput multiplier) is 1 at BF16. `Penalty_para` (inter-node
  throughput loss) is held at 1: trainer nodes are data-parallel replicas (gap A-ii, A-v).

**One forward pass.**
```
tok_batch = B * (P + R)
C_layers  = 2 * N_act * tok_batch
C_attn    = c_causal * B * E[(P + R)^2] * A
    E[(P + R)^2] = P^2 + 2 * P * R + E[R^2]
```
- `c_causal = 2` under causal masking (half the query–key pairs), 4 otherwise.
- The quadratic term uses the full second moment `E[R^2]`, not `R^2`, so length variance raises
  attention cost. Embedding/unembedding FLOPs are excluded.
- `r_act = 1` (`recomp_act`): full activation checkpointing (one extra forward). `r_old = 1`
  (`recomp_old`): old-policy log-probs recomputed on the trainer (INTELLECT-2 style). The feasibility
  study uses `r_act = 1`, `r_old = 0`, so an update costs **8** FLOP/param/token against rollout's 2 — a
  4x ratio, not 3x.
- Attention passes 20% of layer FLOPs at `R ≈ 0.2 * N_act / A` (`attn_significance_T`).

**Memory per trainer node.** Each node holds a **full model replica**, sharded only across its own GPUs
(`N_shard = g_tr`). The general form, for a ZeRO-3 group of `N_shard` GPUs:
```
M_state = (b_w,tr + b_g + b_opt) * N_tot * (g_tr / N_shard)          weights, gradients, optimiser
M_activ = 2 * c_act * s_μ * (P + R) * D * L                          site-parallel: one micro-batch per node
        = that * g_tr                                                data-parallel: one per GPU
    c_act = 1 with r_act = 1, else 20;  s_μ = sequences per micro-batch (seqs_per_micro_per_gpu)
fits    = M_state + M_activ <= HBM_tr
```
- With `N_shard = g_tr` the state term is the whole replica, independent of node size — which is
  why a 16-GPU node cannot train Llama-3.1-405B (3.3 TB needed, 1.28 TB available) and a 128-GPU node
  can (10.2 TB).
- `fits` is **enforced**: a configuration that fails it is inadmissible (it would need cross-node model
  parallelism, which the model excludes). Not counted, and would only tighten it: the largest gathered
  FSDP unit, collective/workspace buffers, a master-weight copy.
- `grad_accum = B / (n_tr * seqs_resident_per_node) / opt_steps` is reported, not used.

## 3. Rollout

```
T_roll = n_waves * (T_dec + T_kv + T_pre + T_env)       one wave each: decode, KV reads, prefill, environment
C_roll = ω * B * (C_pre + C_dec)                        FLOP of one batch, whatever k_r
```
(Code: `t_rollout = T_roll / k_r`, `c_rollout_total = C_roll`.)

**Serving group.** `t` whole nodes pool HBM, bandwidth and FLOP/s around **one** copy of the weights.
`t = 1` is a single node — the decentralised case, since tensor parallelism over a WAN is not viable.
```
BW_grp     = t * BW_HBM                                  (grp_bw)
F_grp      = t * F_inf * tput_mult_inf                   (grp_flops)
M_free     = t * HBM_inf - M_tot                         (all experts resident)
model_fits = M_free > 0
```

**Decode.** Each of the `R` decoding steps streams the decode weights once, however many sequences share
the group, or is limited by their compute:
```
T_dec   = R * max(M_dec / BW_grp,  s̄ * C_tok / F_grp)          (t_decode = max(t_dec_mem, t_dec_comp))
C_tok   = C_dec / R = 2 * N_act + 4 * A_dec * L̄                 FLOP per decoded token
C_dec   = 2 * N_act * R + 4 * A_dec * (P * R + E[R^2] / 2)      (c_decode)
```
- The weight term `R * M_dec / BW_grp` (`t_dec_mem`) is, for a dense model, **independent of batch
  occupancy**: a group pays the full weight-streaming cost per token whether it serves one sequence or a
  hundred. It falls only with `t` (more pooled bandwidth) — this is the term that sets the decentralised
  ceiling.
- MoE decode reads every routed expert that any of the step's `s̄` tokens selects (`ModelSpec.decode_read_params`).
  With `N_exp` routed-expert params, `E` experts per layer and top-`k` routing, assumed uniform:
  ```
  f(s̄)     = 1 - (1 - k/E)^s̄                                   fraction of routed experts touched
  M_dec(s̄) = b_w * min( (N_act - N_exp*k/E) + N_head + N_exp*f(s̄),  N_tot )
  ```
  `M_dec(1) = b_w * (N_act + N_head)`, the dense formula, so the latency floor (one sequence per node) is
  unchanged; by `s̄ ≈ 64` the read is 8–17× that (Qwen3-30B-A3B 8×, Qwen3-235B 10×, DeepSeek-V3 16×), close
  to `M_tot`. Uniform routing touches the most distinct experts, so this is an upper bound for real
  (skewed) routing. Shared experts and dense layers sit in the always-read part. Models without routing
  fields (`p_routed = 0`) fall back to the dense formula. HBM capacity above still holds every expert,
  and KV traffic stays dense (deviation 2).
- Decode attention sums `4 * A_dec * s` over positions `s = P .. P + R`; the causal halving is already in
  that sum, so the coefficient is 4, not `c_causal`.
- MLA (`attention = "mla"`) runs decode *absorbed*: scores and values are taken against the `r_kv`-wide
  latent, so `A_dec = L * n_q * (2 r_kv + d_r) / 2` -- `4 A_dec = C_a` in the R1-Zero compute post
  (16,990,208 for DeepSeek-V3). Prefill and training run *naive*, `A = L * n_q * (d_k + d_r + d_v) / 2`
  (`4 A = C_n`, 4,997,120). For DeepSeek-V3 the cache is 57x smaller than full MHA's (3.6x smaller
  than 8-head GQA's), but decode attention does 4.25x the FLOPs of MHA, so at long context MLA decode
  turns compute-bound where GQA is memory-bound.

**KV cache.** Each sequence reads its own cache once per decoded token:
```
κ      = b_kv * L * 2 * n_kv * d_h                       (MHA/GQA)                          (kv_per_tok)
       = b_kv * L * (r_kv + d_r)                         (MLA: one latent + RoPE key per token per layer)
L̄      = P + E[R^2] / (2R) = P + (1 + c_v^2) * R / 2     mean context per decoded token
T_kv   = R * s̄ * κ * L̄ / (BW_HBM * kv_shard)                                                 (t_inf_attn)
    kv_shard = min(t, n_kv * max(1, s̄))                  (n_kv -> 1 for MLA: the latent is shared by all heads)
```
- `R * κ * L̄ = κ * (P * R + E[R^2] / 2)` is the KV bytes one sequence reads over its decode (`vol_kv`).
  `L̄` exceeds `P + R/2` because longer responses contribute more decoded tokens.
- KV shards over heads first (up to `n_kv`) then over the batch, so `t` keeps helping past the head
  count. The AllReduce/AllToAll collectives this implies are **not** charged (gap A-iv).

**Concurrency and waves.** A wave is one continuously-batched pass of up to `s_par` sequences per group.
Each batch needs `ω * B` sequences — the oversampled ones generated alongside it, not after it — and
`k_r` batches are in flight.
```
s_par   = floor(M_free / (κ * R_max))                   sequences one group holds at once  (seq_par)
n_fl    = k_r * ω * B                                   sequences in flight                (n_flight)
a       = min(floor(n_inf / t), ceil(n_fl))             active groups                      (active_groups)
n_waves = ceil(n_fl / (s_par * a))
s̄       = n_fl / (a * n_waves)                          mean fill, not s_par               (seqs_per_wave)
```
- Provisioning is for a max-length sequence (`kv_provisioning = "peak"`), the conservative bound on
  concurrency. `"expected"` provisions `κ * (P + R/2)` instead. When `max_response_len` is set the peak
  excludes the prompt — a ~`P / R_max` (2.5% at the defaults) underestimate of the peak.
- Pipelining (`k_r > 1`) is nearly free while `s̄` stays under `s_par` at `k_r = 1` (each wave carries
  `k_r` times the sequences at almost the same weight-streaming cost; only `T_kv` and the compute term
  grow). Once the slots are full, `n_waves` grows with `k_r` and the gain cancels unless the pool grows.
- Spare groups run a wave at lower occupancy rather than idle; the floor is one sequence per group,
  because splitting a sequence across groups is `t`'s job. So once `floor(n_inf / t) >= n_fl`, extra
  inference hardware does nothing.
- Charging the mean fill rather than a full `s_par` per wave avoids double-counting the last,
  mostly-empty wave (deviation 1 in `SIMULATOR_MAP.md`).

**Prefill and environment.**
```
T_pre = s̄ * C_pre / F_grp
C_pre = 2 * N_act * P + c_causal * P^2 * A              (divided by G under prefix caching)    (c_prefill)
T_env = environment latency per wave                    (0 in the study)                       (t_env_per_rollout)
```

**Approximations and oversampling.**
- Every time above is charged at the **mean** length `R`. That holds when continuous batching keeps
  slots full across step boundaries; in a single-wave step the last sequence to finish is nearer
  `R_max`, so the floor is optimistic by up to `R_max / R` (gap A-vii).
- `ω` enters time through `n_fl`, so it costs time only once the extra sequences overflow the
  groups available: with spare groups it is absorbed in parallel; with no spare capacity it adds waves
  in proportion, as a serial multiplier would. Its compute is always paid in full.
- `ω` is an input (`oversample_override`, 1.5 in the study). If set to `None` it is derived from a
  task success rate `p` under zero-advantage filtering: `ω = 1 / (1 - p^G - (1 - p)^G)`. That
  single-`p` form understates `ω` for bimodal datasets; the measured `1 / E_p[f(p)]` is 1.5–4.7x.

## 4. Verifier

```
Rule-based:  T_ver = ω * B * t_ver / n_workers                               (seconds_per_rollout, n_verifier_workers)
Model-based: T_ver = 2 * N_ver * ω * tok_batch / F_ver                       (prefill only; short verdicts)
```
The study uses the rule-based verifier at 0.5 s/rollout over 10,000 workers: about 5 s per step.

## 5. Communication

```
T_bc   = M_tot / (c * BW_WAN) + ℓ                                           one full broadcast
T_sync = 2 * b_g * N_tot / (c_g * BW_WAN) + ℓ        (n_tr > 1; else 0)      one gradient all-reduce
    BW_WAN = link_Mbps * 1e6 / 8
```

**Weight broadcast.** The trainer sends the new weights to every inference node, compressed by `c`
(quantisation and sparsification together; 16x in the study = int4 x 4x).
- Paid once per `k_b` steps (§1). `k_b = 0` and `k_b = 1` both broadcast every step. Rollout pipelining
  (`k_r`) does not change it. (Code: `broadcast_time` returns `T_bc / max(k_b, 1)`.)
- One-directional, single link, no topology (relay trees, fan-out) and no rollout upload.

**Gradient all-reduce** (`train_distributed`, the default). Trainer nodes sit at separate sites, so every
step the replicas average their gradients over the same link as the broadcast.
- `c_g = 150` (Rahman's default: 4-bit + top-k sparsification with error feedback; Covenant-72B ran
  146x). The broadcast keeps its own `c` (16x).
- Sent and received (the factor 2), and paid **every step**: `H = 1`, and unlike the broadcast it is
  not amortised by `k_b` or `k_r`. It binds only if `c_g < 2 * c / k_b`: at 150x vs 16x it is ~0.21x the
  broadcast (87 s vs 406 s for Llama-405B at 1 Gbps). At 16x it would be 810 s, halving the ceiling.
  Because no staleness setting amortises it, it caps what staleness can buy (~1.2e27 FLOP at 1M GPUs, 180 d).
- Overlapped with compute, hence `T_upd = max(T_comp, T_sync)`. More trainer nodes cannot shorten
  it, so it is a per-step floor for any run needing more than one trainer node.
- `train_distributed = False` is the co-located trainer (datacentre fabric, sync free); the
  centralised comparator's 1 Tbps link makes it ~1 s either way.

## 6. Diagnostics (reported, not used by the solver)

```
MFU_model  = (3 / (3 + r_act + r_old)) * C_upd / (T_upd * F_tr^pk * n_tr)
MFU_hw     = C_upd / (T_upd * F_tr^pk * n_tr)
tok/s_train = tok_batch / T_upd
tok/s_inf   = B * R * ω / (T_roll / k_r)              (peak: while generating)
tok/s_inf,achieved = B * R * ω / T_step               (whole step: matches papers' total-gen / wall-clock)
flop_ratio    = C_roll / C_upd
gputime_ratio = ((T_roll / k_r) * GPUs_inf) / (T_upd * GPUs_tr)
```
`MFU_model` / `MFU_hw` only see the trainer's own `T_upd`, so they echo the `u_tr` input. The
**achieved** whole-cluster MFU (§8) divides all FLOPs done by `T_step` times every allocated GPU's
peak, so a pool idling on the other stage drags it down.

## 7. Building a cluster from GPU counts (`FeasConfig.build`)

The solver works in **GPUs** and converts to nodes:

- **Trainer.** Nodes of up to `g_tr,max = 128` GPUs, each a full replica (`N_shard = g_tr`). If
  one node suffices it is right-sized **down** to the requested count; otherwise
  `n_tr = ceil(GPUs_tr / 128)` full nodes.
- **Inference.** At least `GPU_STEP = 16` GPUs. With `t = 1`, nodes of up to `g_inf,max`
  (16 decentralised, 72 centralised), one node right-sized down when it suffices. With `t > 1`, whole
  serving groups of `t` full nodes.
- Fixed per-step settings: `R_max = 2 * R`, prefix caching on, `r_act = 1`, `η_bw = 0.85`,
  `ℓ = 0.5 s`, rule verifier at 0.5 s/rollout over 10,000 workers, site-parallel activations.

```
C_step  = C_upd + C_roll                              (node-count independent)
N_steps = C_RL / C_step
T_run(GPUs_tr, GPUs_inf, t) = N_steps * T_step,   or ∞ if !model_fits or !fits
```

## 8. Solver (`feasibility/solver.py`)

One routine sizes everything, so the two solvers built on it cannot disagree.

**`min_gpus_for_tsb(τ)`** — smallest cluster whose step fits a per-step time budget `τ`:
```
k_b >= 1:  T_bc / k_b <= τ,     τ_roll = τ_upd = τ
           and, if k < 2 k_b + k_r - 1:  rem = (k + 2 - k_b) * τ - T_bc,
                                (τ_roll, τ_upd) = (min(τ, a * rem / k_r), min(τ, (1 - a) * rem))  for a in {0.05, ..., 0.95}
k_b = 0:   rem = τ - T_bc,      (τ_roll, τ_upd) = (a * rem, (1 - a) * rem)  for a in {0.2, 0.3, ..., 0.8}

GPUs_inf = smallest multiple of 16 with  T_roll / k_r + T_ver <= τ_roll            (bisection)
GPUs_tr  = max( ceil16((M_state + M_activ) / HBM_gpu),                             memory
                ceil16(C_upd / (u_tr * F_gpu^pk * τ_upd)) )                        compute
```
- Tried for every `t` in `{1, 2, 4, ..., inf_tp_max}` and every split; the cheapest wins. So `t`
  rises only when a larger group buys hardware back.
- With `t = 1` the inference floor starts at 16 GPUs and walks up to the smallest node that holds
  the weights; with `t > 1` the floor is one full group.
  The bisection assumes rollout time is non-increasing in inference GPUs.
- Rejected unless the **built** cluster (after rounding to whole nodes/groups) has finite time,
  passes both memory checks, and fits the stock.
- At `k_b = 0` the split grid cannot land on an exact stage boundary, so `optimal_split` doubles its
  starting budget (up to 8 times) until the routine can reproduce it, then bisects back down.

```
min_cluster(window)   = min_gpus_for_tsb(window / N_steps)            min GPUs to finish in the window
optimal_split(budget) = min_gpus_for_tsb(τ*), with τ* the smallest budget that still fits
                        `budget` GPUs (bisection to 1e-4 relative)    fastest run on a fixed fleet
```
- `evaluate(window)` returns the minimum cluster if feasible, else the **full-stock optimal split**: the
  fastest achievable wall-clock and the GPUs that reach it. `no-fit` means the weights exceed one
  serving group or the replica exceeds one trainer node.
- In by-stock sweeps a node is capped at half the stock (`min(g, floor(stock / 2))`), so a small
  fleet still forms one trainer and one inference node.

**Maximum achievable compute** on a fixed stock and window:
```
C_RL,max(T)  = C_step * T / T_step*                          (T_step* from optimal_split(stock))
MFU_achieved = C_step / (T_step* * Σ_allocated F^pk)
```
For a staleness budget `k`, `best_lag_split` solves this at each split `(k_r, k_b)` from full overlap
(`k_r = k + 1 - 2 k_b`) to the most batches the version chain allows (`k_r = k + 2 - k_b`), and keeps the one with
the smallest `T_step*`. The feasibility charts and tables do this at `k = 2`, for minimum GPUs as well (fewest GPUs that
make the window); 2g is the exception, at full overlap. The default config keeps `k_b = k_r = 1`. `k_b = 2` wins only
when the broadcast outlasts generation and the update together, `k_r > 1` when generation is the longest stage.

**Required link** — the slowest `link * compression` that keeps the broadcast hidden:
```
solve the operating point with the link effectively free (1e9 Mbps), then
budget   = k_b * max(T_upd, T_roll / k_r + T_ver) - ℓ
Mbps_1x  = 8 * M_tot / budget / 1e6
```
Solving at a free link stops the answer depending on the link it is measuring; quoted at 1x, so a real
compression factor divides it.

**Power and export caps.**
```
GPUs_per_site = site_MW * 1e6 / (P_board * 1.96 * PUE)     1.96 server overhead, PUE = 1.2 (facility draw at the meter)
TPP_chip      = F_gpu,bf16^pk * 16                         (= FLOP-equivalents at a uniform BF16 rating)
g_cap         = min( floor(16 * TPP_H100 / TPP_chip), floor(16 * 80 GB / HBM_gpu) )
```

## 9. Distributed-training penalties (optional, `PenaltySpec.enabled`)

Ported from Rahman's simulator (`penalties.py`, functions identical to `evasion_calculator.py` @ 7b94d81).
Off by default; with it off every number above is unchanged. `f_tail(n)` is his slowest-of-`n` tail:
```
f_tail(n) = 1 + m * 0.05 * log2(n)          m (code: by `mode`): 1 synchronous/none, 0.4 relay (default),
                                                              0.3 backup_workers, 0 threshold/async
```

**Trainer.** Replicas are groups of `n_pp` pipeline stages (`n_pp = ceil((M_state + M_activ) / HBM_tr)`,
1 when a replica fits a node); `n_rep = floor(n_tr / n_pp)`.
```
T_rep  = C_upd / n_rep / F_tr                                      one replica's update on one stage slot
T_comp = T_rep                                                     n_pp = 1
       = (m_μ + n_pp - 1) * (T_rep / (n_pp * m_μ) + (T_handoff + ℓ_pp) * f_tail(n_pp))     n_pp > 1 (GPipe, m_μ = 8)
    T_handoff = 2 * (tok_batch / n_rep) * D * b_w,tr / C_act / m_μ / BW_pp
T_sync = (§5 trainer all-reduce) * f_tail(n_rep)                                n_rep > 1
H      = 1 (synchronous DDP; see below). Unset: ceil(T_sync / T_comp), Rahman's DiLoCo, for parity only
T_upd  = max(T_comp, T_sync / H)                                   streaming; else T_comp + T_sync / H
```
- The sync uses the trainer link (§5): the WAN for a distributed trainer, else the co-located fabric
  (`g_tr * 50 GB/s`, 400 Gb/s IB per GPU, 10 µs). Pipeline handoffs default to the fabric
  (`pp_bw`). WAN/regional values with `h_inner = None` reproduce his flat and PP-group DiLoCo.
- `mem.fits` still gates the solver, so pipelined trainers (`n_pp > 1`) only arise in scenarios built
  directly (e.g. testing 16-GPU trainer nodes).
- `H = 1` because local steps have no clean RL meaning: between syncs each replica holds a different
  policy, so inference must either sample from one replica (off-policy for the rest), wait for the
  average (staleness `>= H`), or run as `n_rep` separate RL runs merged every `H` steps. His `η_H` is
  calibrated on pre-training DiLoCo with a fixed data stream; in RL the data depends on the policy, so
  replica drift also shifts what is sampled. At `H = 1`, `η_H = 1` and the replica loss is exactly 1.

**Inference.** No gradients move, so no quality terms apply; only throughput:
```
T_roll *= f_tail(a)                 each wave ends when its slowest serving group does
T_bc   *= f_tail(n_inf)             the fan-out ends when the slowest receiver does
```
Tails use `inf_mode`, **async by default**: streaming generation never waits on a slow node, so both
tails are 1. `relay` gives `1 + 0.02 * log2(n)` (x1.25 at ~6k nodes) as a sensitivity. Not modelled:
pipelining one model across inference nodes (still no-fit) and tensor-parallel collectives (gap A-iv).

**Goodput** stretches the run, `T_run = N_steps * T_step / u_good`, with `u_good = u_good,tr * u_good,inf`:
`u_good,tr` is his `reliability()` over the trainer GPUs (checkpoint/restart semantics by mode), and
`u_good,inf = exp(-λ * t_rec)` — a failed inference node loses only its in-flight sequences, nothing stalls.

**Quality** discounts what the compute is worth and never changes time:
```
η = η_H * η_comp * η_act * η_mit * η_rep
    η_H    = max(0.4, 1 - α(N) * log10(H)),  α(N) = 0.08 / (1 + log10(N_tot / 1e9) / 5)   n_rep > 1
    η_comp = his pseudo-gradient table at the gradient compression (EF, "expected")    n_rep > 1
    η_act  = q(C_act) ^ (2 * (n_pp - 1))                                               n_pp > 1
    η_mit  = 0.85 threshold, 0.97 async, else 1                                        n_rep > 1
```
His replica penalty is a loss multiplier `M^β(N,H)` that he turns into FLOP through the Chinchilla
pre-training law. Here the multiplier is reported (`pen.replica_loss`) and the Chinchilla conversion
(`penalties.replica_flop_penalty`) is for separate reporting only — it asks what from-scratch
pre-training compute buys back the loss, which has no RL analogue. Both are 1 at `H = 1`.

**In the solver.** `T_run = N_steps * T_step / u_good`, and `min_cluster` shrinks the per-step budget by
`u_good`. `η` is carried on every result (`evaluate`, the max-compute point) but **never sizes anything**:
quality-adjusted compute, `C_RL * η`, is a separate presentation. Because the broadcast tail grows with
the inference node count the solver picks, the solver now also checks that the composed step fits its
budget. Toggle: `FeasConfig.penalty`; `python -m analysis --penalties` for the figures.

### What this means at the threat-model operating point

Llama-3.1-405B, H100, 16-GPU inference nodes, distributed 128-GPU trainer nodes, 1 Gbps, 16x,
`R = 20k`, `B = 65,536`, `ω = 1.5`, 1.5M-GPU stock:

| Term | Value |
|---|---|
| `T_bc` | **406 s — the binding stage, by 5 s** |
| `T_sync` | 87 s: 2 × 810 GB / 150 over 1 Gbps, every step (hidden under the update) |
| `T_upd` | 405 s on 31,232 trainer GPUs (244 nodes) |
| `n_fl` | 98,304 sequences over 6,443 inference nodes: 1 wave at ~15 per node (`s_par` = 22) |
| Weight term of `T_dec` | 354 s — streaming `M_dec` = 806 GB (`N_act + N_head`) 20,000 times through one node |
| `T_roll` = 354 + 47 (`T_kv`; decode is memory-bound, so the compute term hides) | 401 s |
| GPUs allocated | 134,320 of 1,500,000: more hardware cannot shorten a step below these floors |
| `C_RL,max` | 2.6e26 (180 d), 1.0e27 (720 d) |

So at the stock frontier decode (401 s) and the weight broadcast (406 s) nearly tie. Lifting the broadcast raises the
ceiling, since a second batch in generation (`k_r = 2`) then hides decode: 4.8e26 at 32x compression, 5.7e26 at 64x.
Lifting decode alone helps less, through `k_b = 2`: 3.1e26 with 32-GPU nodes, 3.8e26 with 128. The broadcast is set by
`BW_WAN * c` (1 Gbps x 16) and `k_b`, decode by `BW_HBM` per node and `k_r`. The trainer's all-reduce only takes over if
gradients are compressed less than ~32x (810 s at 16x, halving the ceiling), or once the other two floors are lifted.

### Headline numbers

Not repeated here, so they cannot go stale: minimum GPUs per target and window are chart 2a and
table A1, maximum `C_RL` by stock 2b / A3, decentralised vs centralised 2n-2q, the HBM-bandwidth lever
2j, the link each model needs 2g, the two walls 2v, staleness 2w/2x, steps by batch and length
2y/2z. `python -m analysis show <name>` prints any of them.

## Inputs used in the feasibility study (`FeasConfig` defaults)

| Input | Value |
|---|---|
| Model | Llama-3.1-405B: `N_tot` 405B, `N_act` 401B, `L` 126, `D` 16,384, `n_q` 128, `n_kv` 8, `d_h` 128 |
| Batch | 128 prompts x 512 responses = 65,536 (scaled per budget in the dashboard's per-target charts: 256 → 65,536 in x4 rungs) |
| `P`, `R`, `c_v` | 1,000; 20,000; 0.5 |
| `ω`, `k_b`, `k_r` | 1.5; 1; 1 (maximum staleness `k` = 2) |
| Precision | BF16 weights/grads/KV; optimiser 4 B/param (Muon) |
| `u_tr`, `u_inf`, `η_bw` | 0.40, 0.30, 0.85 |
| GPU | H100: 989 TFLOP/s BF16, 80 GB, 3.35 TB/s, 700 W |
| Nodes | 128-GPU trainer at separate sites, 16-GPU inference, `t = 1` (centralised comparator: 72-GPU, `t <= 4`, 1 Tbps) |
| Network | 1 Gbps, 0.5 s latency for both the broadcast (`c` = 16) and the trainer all-reduce (`c_g` = 150) |
| Stock | 1.5M GPUs; 1 MW sites |
