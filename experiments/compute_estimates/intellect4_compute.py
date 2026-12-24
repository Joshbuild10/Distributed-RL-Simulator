#!/usr/bin/env python3
"""
intellect4_compute.py -- Prime Intellect INTELLECT-4: SFT + RL training FLOPs and MFU.
Source: https://www.primeintellect.ai/papers/intellect-4.pdf (fetched 2026-12-19).

DISCLOSED
  Model: DeepSeek-V4-Flash-Base, 284B total / 13B active, 43 layers, hybrid sparse attention.
  RL (Sec 3.4, 2.1):  1,130 steps, ~9.5 days, 456 B200 (192 trainer + 264 inference), 0.6T tokens,
         2,048-4,096 rollouts/step ("4,096 for most of the run"), ">5M rollouts".
         Trainer: median 944k tok/s fwd+bwd = 22.5% of the BF16 peak with attention, 17.4% at 6N.
         Inference: ~1,750 output tok/s/GPU over 264 GPUs, ~75k context/request, ~99% prefix reuse,
         speculative decoding (3 draft tokens/step, acceptance length 2.38). Broadcast 43 s.
  SFT (Table 5):  3,600 steps x 72 sequences x 512k tokens (136B). GPU count and time NOT given.
  SFT data: 35.5B of 74.0B tokens are assistant tokens.
  Pretraining of the base (arXiv 2606.19348): 32T tokens.

CONVENTION: model FLOPs (fwd+bwd = 3x fwd, except the CSA indexer, which runs forward only).
Attention is causal: a query reads only earlier entries. The paper's MFU is not causal: prime-rl
(trainer/perf.py, layers/attn.py, deepseek_v4/attention.py; main, 2026-12-19) charges every query the
whole document's HCA and indexer entries, so its 22.5% overcounts by ~9%. Both are printed.
Activation recompute and rejected draft tokens are hardware overhead; drafts are shown separately.
No KL reference model is described, so none is counted.
Excluded: generating the SFT data, the drafter, evaluations, ablations, failed runs.
"""

# ---------------- disclosed ----------------
T_RL, STEPS, DAYS = 0.6e12, 1130, 9.5
G_TRAIN, G_INF = 192, 264
TRAIN_TPS, MFU_ATTN, MFU_6N = 944e3, 0.225, 0.174
OUT_TPS_GPU, CTX_REQ = 1750, 75_000
DRAFT, ACCEPT = 3, 2.38
BATCH_MAX, T_BCAST = 4096, 43
T_SFT = 3600 * 72 * 512 * 1024
ASSISTANT_FRAC = 35.5 / 74.0
T_PRETRAIN = 32e12
PEAK_BF16, PEAK_FP8 = 2.25e15, 4.5e15       # B200 dense

# ---------------- architecture (HF config.json + inference/model.py) ----------------
D, LAYERS, VOCAB = 4096, 43, 129280
HEADS, HEAD_DIM, Q_RANK, O_RANK, O_GROUPS = 64, 512, 1024, 1024, 8
N_CSA, N_HCA, WINDOW, CSA_TOPK = 21, 20, 128, 512
IDX_HEADS, IDX_DIM = 64, 128
EXPERTS, D_EXPERT = 6 + 1, 2048             # top-6 routed + 1 shared

# ---------------- assumed ----------------
SFT_LEN = (14_000, 40_000, 100_000)         # token-weighted SFT document length (plain mean is 14k)


def active_params():
    """Parameters used per token, from the config (embedding lookup excluded)."""
    attn = D * Q_RANK + Q_RANK * HEADS * HEAD_DIM + D * HEAD_DIM \
        + O_GROUPS * O_RANK * (HEADS * HEAD_DIM // O_GROUPS) + O_GROUPS * O_RANK * D
    moe = EXPERTS * 3 * D * D_EXPERT + D * 256
    csa = 4 * D * HEAD_DIM + Q_RANK * IDX_HEADS * IDX_DIM + 4 * D * IDX_DIM + D * IDX_HEADS
    hca = 2 * D * HEAD_DIM
    return LAYERS * (attn + moe) + N_CSA * csa + N_HCA * hca + D * VOCAB


def attn_terms(pos):
    """Forward FLOPs of one query that can see pos earlier tokens: (attention matmuls, CSA indexer)."""
    keys = LAYERS * min(WINDOW, pos) + N_CSA * min(CSA_TOPK, pos / 4) + N_HCA * pos / 128
    return 4 * HEADS * HEAD_DIM * keys, N_CSA * 2 * IDX_HEADS * IDX_DIM * pos / 4


def attn_fwd(pos):
    return sum(attn_terms(pos))


def attn_train(length, causal=True):
    """Training attention FLOPs per token of a document. Causal: the mean query sees length/2 tokens.
    causal=False is prime-rl's count, where every query sees the full length."""
    matmul, indexer = attn_terms(length / 2 if causal else length)
    return 3 * matmul + indexer


def main():
    N = active_params()
    wall = DAYS * 86400
    print("=" * 92 + "\n  INTELLECT-4 -- training compute\n" + "=" * 92)

    # [1] per-token cost, paper vs first principles
    rate = TRAIN_TPS / G_TRAIN
    c_lab, n_lab = MFU_ATTN * PEAK_BF16 / rate, MFU_6N * PEAK_BF16 / rate / 6
    lo_n, hi_n = 1e4, 1e6                   # invert prime-rl's formula for the document length
    for _ in range(60):
        mid = (lo_n + hi_n) / 2
        lo_n, hi_n = (mid, hi_n) if attn_train(mid, causal=False) < c_lab - 6 * n_lab else (lo_n, mid)
    doc = lo_n
    c_lrn = 6 * N + attn_train(doc)
    print(f"  [1] active params: config {N/1e9:.2f}B | implied by the paper's 17.4% {n_lab/1e9:.2f}B")
    print(f"      training FLOP/token implied by 22.5%: {c_lab:.3e} = 6N x {c_lab/(6*n_lab):.2f}")
    print(f"      prime-rl's formula gives that at a token-weighted document length of {doc:,.0f}")
    print(f"      same length, causal: {c_lrn:.3e} = 6N x {c_lrn/(6*N):.2f} "
          f"-> {c_lrn*rate/PEAK_BF16:.1%} MFU instead of 22.5%")

    # [2] RL learner
    lin_l, lrn = 6 * N * T_RL, c_lrn * T_RL
    busy = T_RL / (TRAIN_TPS * wall)
    print(f"\n  [2] RL learner: 6N {lin_l:.2e} | with attention {lrn:.2e} (paper's count {c_lab*T_RL:.2e})")
    print(f"      trainer busy {busy:.0%} of wall-clock at the median rate; if 100% busy "
          f"{TRAIN_TPS*wall:.2e} tokens, {c_lrn*TRAIN_TPS*wall:.2e} FLOP")

    # [3] RL sampler: every new token forwarded once
    out = OUT_TPS_GPU * G_INF * wall
    new_in = out * (1 - ASSISTANT_FRAC) / ASSISTANT_FRAC
    tok_s = out + new_in
    c_s = 2 * N + attn_fwd(CTX_REQ)
    smp, smp_min, lin_s = c_s * tok_s, c_s * T_RL, 2 * N * tok_s
    draft = out * ((DRAFT + 1) / ACCEPT - 1) * c_s
    print(f"\n  [3] RL sampler: {out:.2e} output + {new_in:.2e} new input = {tok_s:.2e} tokens "
          f"({tok_s/T_RL:.2f}x trained)")
    print(f"      2N {lin_s:.2e} | with attention {smp:.2e} | floor (trained tokens only) {smp_min:.2e}")
    print(f"      rejected draft positions add {draft:.2e} hardware FLOP")

    rl, rl_lin = lrn + smp, lin_l + lin_s
    lo, hi = 0.55 / 0.6 * (lrn + smp_min), c_lab * TRAIN_TPS * wall + smp + draft
    print(f"\n  RL TOTAL  {rl:.2e}  (range {lo:.1e}-{hi:.1e}; linear only {rl_lin:.2e})")

    # [4] SFT
    sft = [T_SFT * (6 * N + attn_train(n)) for n in SFT_LEN]
    sft_lin = 6 * N * T_SFT
    print(f"\n  [4] SFT: {T_SFT:.3e} tokens | 6N {sft_lin:.2e} | with attention {sft[1]:.2e} "
          f"({sft[0]:.2e}-{sft[2]:.2e})")
    print(f"  POST-TRAINING TOTAL  {rl+sft[1]:.2e}  (linear only {rl_lin+sft_lin:.2e})")

    # [5] vs pretraining, linear / linear
    pt = 6 * N * T_PRETRAIN
    print(f"\n  [5] base pretraining 6N {pt:.2e} | RL {rl_lin/pt:.1%} | SFT+RL {(rl_lin+sft_lin)/pt:.1%}")

    # [6] MFU over the whole wall-clock
    print(f"\n  [6] MFU over 9.5 days   ({(G_TRAIN+G_INF)*wall/3600:,.0f} GPU-h)")
    for name, f, g in (("trainer", lrn, G_TRAIN), ("inference", smp, G_INF), ("all 456", rl, G_TRAIN + G_INF)):
        r = f / (g * wall)
        print(f"      {name:<10}{r:.2e} FLOP/s/GPU   {r/PEAK_BF16:6.1%} of BF16   {r/PEAK_FP8:6.1%} of FP8")

    # [7] consistency
    step = wall / STEPS
    print(f"\n  [7] step {step:.0f} s: trainer {T_RL/STEPS/TRAIN_TPS:.0f} s for {T_RL/STEPS:.2e} tokens, "
          f"broadcast {T_BCAST} s")
    print(f"      {STEPS} x {BATCH_MAX} = {STEPS*BATCH_MAX/1e6:.2f}M rollouts at most, against '>5M'; "
          f"at least {T_RL/(STEPS*BATCH_MAX):,.0f} tokens/rollout")


if __name__ == "__main__":
    main()
