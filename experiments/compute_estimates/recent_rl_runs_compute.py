#!/usr/bin/env python3
"""
recent_rl_runs_compute.py -- RL against pre-training compute for Beam, Mistral Large 4 and MiMo-V2.6,
and the measured stage times of the two MiMo runs. Sources read 2026-12-25.

SOURCES
  Beam (Reflection):    arXiv 2611.26358 and reflection.ai/blog/introducing-beam
  Mistral Large 4:      technical_report.pdf in huggingface.co/mistralai/Mistral-Large-4-1T-A52B (Sections 2.3, 4.3, 4.4)
  MiMo-V2.6 (Xiaomi):   arXiv 2610.11959 (Sections 3.1, 4.1, 5.1); per-step values from the trainer's logs at
                        mimo.xiaomi.com/rl/mimo-v26 (series-pro.json, series-flash.json, status-*.json)
  Inkling 2 Small:      thinkingmachines.ai/news/inkling-2-small (tokens per rollout only; see inkling2_small_rl_compute.py)

CONVENTION: linear model FLOP, 2N per token sampled + 6N per token trained = 8N x tokens, as in the Inkling 2 Small
estimate. Attention, activation recompute, re-prefill and draft models are left out, so RL totals are lower bounds and
no utilisation is reported (it would not compare with runs that count attention).

NOT DISCLOSED
  Beam: tokens per rollout and rollouts per step, so its RL FLOP is given for three assumed lengths.
  Mistral: total RL tokens (only generated ones), RL steps and duration. Both are bounded here from 7k usable rollouts per
  step and one rollout that lasted 37 h over 136 updates.
  MiMo: GPU count and type (cost only).
"""
from statistics import median

H = 3600


def rl_flop(n_active, tokens):
    return 8 * n_active * tokens


# ---------------- Beam ----------------
BEAM_N, BEAM_PRETRAIN_TOK = 23.4e9, 23.8e12
beam_pre = 6 * BEAM_N * BEAM_PRETRAIN_TOK
beam_pre_gpuh, beam_rl_gpuh = 6144 * 21.9 * 24, 10_500 * 28 * 24
print("Beam (23.4B active, over 100M rollouts)")
print(f"  pre-training {beam_pre:.1e} FLOP, {beam_pre_gpuh/1e6:.1f}M GPU-hours; RL {beam_rl_gpuh/1e6:.1f}M GPU-hours "
      f"({beam_rl_gpuh/beam_pre_gpuh:.1f}x)")
for tokens, why in ((30e3, "Mistral Large 4's generated tokens"), (100e3, "round number"), (3e12 / 17e6, "Inkling 2 Small's mean")):
    f = rl_flop(BEAM_N, 100e6 * tokens)
    print(f"  RL at {tokens/1e3:3.0f}k tokens per rollout ({why}): {f:.1e} FLOP, {f/beam_pre:.0%} of pre-training")

# ---------------- Mistral Large 4 ----------------
ML4_N, ML4_ROLLOUTS, ML4_OUT_TOK, ML4_BATCH = 49e9, 5.36e6, 162.5e9, 7_000
GB200_BF16 = 2.5e15
ml4_pre = 4.15e6 * H * GB200_BF16 * 0.36 * 0.941        # GPU-hours x peak x MFU (attention included) x goodput
steps = ML4_ROLLOUTS / ML4_BATCH                        # upper bound: the 7k counts usable rollouts only
step_s = 37 * H / 136
gpuh = 3104 * steps * step_s / H
f = rl_flop(ML4_N, ML4_OUT_TOK)
print("\nMistral Large 4 (49B active)")
print(f"  {ML4_OUT_TOK/ML4_ROLLOUTS/1e3:.0f}k generated tokens per rollout; code tasks {0.466*ML4_OUT_TOK/(0.2*ML4_ROLLOUTS)/1e3:.0f}k")
print(f"  RL at least {f:.1e} FLOP, {f/ml4_pre:.1%} of pre-training's {ml4_pre:.1e}")
print(f"  at most {steps:.0f} steps of ~{step_s/60:.0f} min = {steps*step_s/86400:.1f} days, {gpuh/1e6:.2f}M GPU-hours "
      f"({gpuh/4.15e6:.0%} of pre-training)")

# ---------------- MiMo-V2.6: per-step logs ----------------
# seconds: whole step, rollout generation, trainer; billions of tokens trained; mean staleness in policy versions
PRO = dict(n=42e9, pretrain=30e12, wall=458_962, restarts=14, cost=2_620_671, cum=75.004e9,
    step=[9570,7225,8495,6851,6958,6941,7819,7747,8662,7589,9423,9063,9416,10492,12882,7992,12808,12593,11831,13695,13510,12952,14180,13161,13385,15652,15287,16311,16711,23187],
    gen=[6514,4433,5557,3593,3497,3132,3654,3471,4376,3502,5556,5252,4963,5451,8900,3976,6218,5917,4267,5171,5236,4587,7216,5856,5115,7882,7153,8096,7378,12560],
    train=[2889,2626,2764,3083,3287,3625,3975,4083,4087,3895,3651,3624,4245,4814,3778,3822,6354,6444,7333,8278,7993,8096,6704,7049,7986,7491,7853,7922,9022,10313],
    tokens=[1.8,1.73,1.86,2.01,2.01,2.12,2.25,2.27,2.33,2.22,2.16,2.33,2.49,2.65,2.29,2.35,2.3,2.49,2.52,2.71,2.7,2.77,2.64,2.97,3.09,2.93,3.15,3.02,3.42,3.43],
    stale=[0,.18,.06,.82,1.17,1.41,1.62,1.75,1.82,1.79,.44,.68,1.01,1.21,0,.82,.21,.68,1.01,1.23,1.2,1.29,.13,.75,1.11,.21,.72,.1,.66,.01])
FLASH = dict(n=15e9, pretrain=48e12, wall=299_140, restarts=5, cost=854_045, cum=81.398e9,
    step=[6483,4899,6923,6726,5653,6107,6354,5832,6192,6220,7042,7013,7122,8172,7552,10193,8000,8930,8765,10142,8203,9131,8377,9434,10867,9454,9747,12066,9521,12433],
    gen=[4443,2496,4429,3770,2442,2477,2804,2584,2786,2881,3427,3330,3332,4087,3510,6917,4298,4585,3632,4932,3432,4209,3474,4515,6487,5185,5068,7249,4690,6431],
    train=[1884,2251,2315,2782,2891,3444,3357,3052,3207,3135,3395,3471,3570,3857,3819,3091,3476,4123,4889,4954,4527,4669,4648,4650,4119,4036,4444,4562,4575,5738],
    tokens=[1.79,1.96,1.94,2.19,2.26,2.3,2.44,2.35,2.33,2.4,2.57,2.59,2.6,2.81,2.69,2.42,2.66,2.82,3.08,3.22,3.05,3.14,3.11,3.2,2.95,3.14,3.27,3.18,3.27,3.7],
    stale=[0,.85,.18,.84,1.28,1.61,1.78,1.74,1.7,1.7,1.7,1.71,1.8,1.89,1.87,0,.84,1.14,1.48,1.59,1.8,1.93,2.03,2.18,.32,.82,1.12,.37,.85,1.19])
MIMO_BATCH = 1568 * 16
print(f"\nMiMo-V2.6: {MIMO_BATCH:,} rollouts per step, staleness set to 4, 30 steps")
for name, r in (("Pro", PRO), ("Flash", FLASH)):
    assert all(len(r[k]) == 30 for k in ("step", "gen", "train", "tokens", "stale"))
    f, pre = rl_flop(r["n"], r["cum"]), 6 * r["n"] * r["pretrain"]
    print(f"  {name}: RL {f:.1e} FLOP, {f/pre:.2%} of pre-training's {pre:.1e}; ${r['cost']/1e6:.2f}M over {r['wall']/86400:.1f} days")
    print(f"    median step {median(r['step']):,.0f} s = {median(r['gen']):,.0f} s generating, then {median(r['train']):,.0f} s training; "
          f"the two fill {(sum(r['gen'])+sum(r['train']))/sum(r['step']):.0%} of the step, so they do not overlap")
    print(f"    completed steps cover {sum(r['step'])/r['wall']:.0%} of the wall-clock time ({r['restarts']} restarts); "
          f"mean staleness {sum(r['stale'])/30:.1f} versions; {r['cum']/30/MIMO_BATCH/1e3:.0f}k tokens per rollout")
