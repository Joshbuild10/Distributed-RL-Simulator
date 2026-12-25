#!/usr/bin/env python3
"""
repredict_recent_runs.py -- Which of the RL runs published in late 2026 disclose enough for the simulator to
re-predict their stage times, and how close it gets with its default efficiencies.

Needed for a full step: GPU type and split, rollouts per step, tokens per rollout, and the architecture.
  INTELLECT-4       trainer rate, decode step time, broadcast and run length are all measured -> update and decode
  Inkling 2 Small   tokens, batch, split and run length, but not the GPU type or the attention -> update only
  Bienenelfe        everything except tokens per rollout -> solve for the length that would match
  Mistral Large 4   generated tokens only, and no step time beyond one 37 h rollout over 136 updates -> no
  Beam              no tokens or batch -> no
  MiMo-V2.6         no GPU type or count -> no

SOURCES (read 2026-12-25)
  INTELLECT-4      primeintellect.ai/papers/intellect-4.pdf, Sections 2.1.2-2.1.4, 3.4, Table 1; see intellect4_compute.py
  Inkling 2 Small  thinkingmachines.ai/news/inkling-2-small; see inkling2_small_rl_compute.py
  Bienenelfe       arXiv 2610.31945, Table 2, Table 26, Section 3.2.3, Appendix I.5

CONVENTION: as in the simulator, an update costs 8 FLOP per active parameter per token with full activation
checkpointing (forward, backward, and the recomputed forward), plus attention, and MFU counts all of it. Published
MFUs leave out the recomputed forward, so they are 3/4 of ours.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from experiments.compute_estimates import intellect4_compute as i4
from feasibility.config import FeasConfig
from feasibility.hardware import GPUS
from specs import ModelSpec

MFU_TRAIN, MFU_INF, BW_EFF = FeasConfig.mfu_train, FeasConfig.mfu_inf, 0.85
err = lambda predicted, measured: f"{predicted / measured - 1:+.0%}"


def update_time(flop_per_token, tokens, gpus, gpu, mfu=MFU_TRAIN):
    return flop_per_token * tokens / (gpus * GPUS[gpu]["flops"] * mfu)


def intellect4():
    # --- update: 6N + attention as disclosed, plus the forward pass that full checkpointing repeats
    N, doc = i4.active_params(), 114_928                       # token-weighted length implied by the published MFU
    per_tok = 8 * N + 4 * i4.attn_terms(doc / 2)[0] + 2 * i4.attn_terms(doc / 2)[1]
    tokens = i4.T_RL / i4.STEPS
    measured, wall = tokens / i4.TRAIN_TPS, i4.DAYS * 86400 / i4.STEPS
    pred = update_time(per_tok, tokens, i4.G_TRAIN, "B200")
    print("INTELLECT-4 (DeepSeek-V4-Flash, 284B/13B): 192 + 264 B200, 4,096 rollouts per step")
    print(f"  tokens per step {tokens/1e6:.0f}M ({tokens/i4.BATCH_MAX/1e3:.0f}k per rollout); {per_tok/(8*N):.2f}x the linear FLOP with attention")
    print(f"  update   measured {measured:.0f} s, predicted {pred:.0f} s ({err(pred, measured)}); implied MFU {MFU_TRAIN*pred/measured:.0%}")
    print(f"  step     measured {wall:.0f} s on average, predicted {pred:.0f} s ({err(pred, wall)}); "
          f"with the measured update {measured:.0f} s ({err(measured, wall)})")

    # --- one decode step on an 8-GPU node: read the experts that the running sequences pick, then the KV cache
    p_routed = i4.LAYERS * 256 * 3 * i4.D * i4.D_EXPERT
    head = i4.D * i4.VOCAB
    m = ModelSpec(is_moe=True, p_total=284e9, p_active=N - head, d_model=i4.D, n_layers=i4.LAYERS, n_q_heads=i4.HEADS,
                  n_kv_heads=1, head_dim=i4.HEAD_DIM, vocab=i4.VOCAB, p_routed=p_routed, n_experts=256, experts_per_tok=6)
    g, node = GPUS["B200"], 8
    bw, flops = node * g["bw_tbs"] * 1e12 * BW_EFF, node * 2 * g["flops"] * MFU_INF      # FP8 doubles the peak
    ctx = i4.CTX_REQ
    entries = i4.LAYERS * i4.WINDOW + i4.N_CSA * i4.CSA_TOPK + i4.N_HCA * ctx / 128
    kv = entries * i4.HEAD_DIM + i4.N_CSA * ctx / 4 * i4.IDX_DIM                          # bytes per sequence, FP8, K = V
    step_s = 20.1e-3
    print("  decode step on one 8-GPU node, FP8, 75k context; measured 20.1 ms (42.2 ms before their CPU-side fixes)")
    for name, tps_gpu in (("benchmark", 1561 * 24 / 16), ("production", 1750 * 264 / 160)):
        seqs = tps_gpu * node * step_s / i4.ACCEPT             # running sequences implied by the published throughput
        read, comp = m.decode_read_params(seqs) / bw, seqs * (i4.DRAFT + 1) * (2 * N + i4.attn_fwd(ctx)) / flops
        t = max(read, comp) + seqs * kv / bw
        print(f"    {name:10s} {tps_gpu:,.0f} tokens/s per decode GPU -> {seqs:.0f} sequences; predicted {t*1e3:.1f} ms "
              f"(weights {read*1e3:.1f}, compute {comp*1e3:.1f}, KV cache {seqs*kv/bw*1e3:.1f}) = {err(t, step_s)}, "
              f"decode efficiency {t/step_s:.2f}")
    print(f"  broadcast measured 43 s for {2*284:.0f} GB in BF16 = {2*284e9*8/43/1e9:.0f} Gbps, far below the network: "
          f"at 1 Gbps with 16x compression the same weights take {2*284e9*8/16/1e9:.0f} s")
    return MFU_TRAIN * pred / measured


def inkling2():
    N, tokens, gpus, wall = 17e9, 3e12 / 1075, 2048 * 3 / 8, 9 * 86400 / 1075
    pred = update_time(8 * N, tokens, gpus, "GB300")
    print("\nInkling 2 Small (594B/17B): 768 trainer GPUs, assumed GB300; attention not disclosed, so left out")
    print(f"  step     measured {wall:.0f} s, predicted update {pred:.0f} s ({err(pred, wall)}); implied MFU at least "
          f"{MFU_TRAIN*pred/wall:.0%} of the BF16 peak if the trainer sets the pace")


def bienenelfe(mfu_i4):
    N, gpus, step = 3.46e9, 96, 16_900 / 256 * 3600 / 1000
    full, window, qdim = 10, 40, 48 * 128                      # layers with full and 512-token attention
    print(f"\nBienenelfe (78B/3.5B): 96 trainer B300, 2,048 rollouts per step, {step:.0f} s per step, 'slightly bottlenecked by the trainer'")
    for mfu in (MFU_TRAIN, mfu_i4):
        row = []
        for seg in (25e3, 50e3, 100e3):                        # token-weighted segment length, not disclosed
            per_tok = 8 * N + 4 * 4 * qdim * (full * seg / 2 + window * 512)
            row.append(f"{step*gpus*GPUS['B300']['flops']*mfu/per_tok/2048/1e3:.0f}k at {seg/1e3:.0f}k")
        print(f"  tokens per rollout that would match at {mfu:.0%} MFU, by segment length: " + ", ".join(row))


if __name__ == "__main__":
    mfu = intellect4()
    inkling2()
    bienenelfe(mfu)
