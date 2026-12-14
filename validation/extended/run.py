"""Extended validation runner: the audit tables behind validation/REPORT.md (audit box).

    python -m validation.extended.run            # everything below (~1 min)
    python -m validation.extended.nemo_rl --check-sources   # re-download NeMo-RL tables + recipes and diff (network)

Nothing here changes model.py, validation/presets.py or the paper figures. MoE decode reads every expert the
batch touches (ModelSpec.decode_read_params); 'p_active-only' rows drop that term for comparison.
"""
from __future__ import annotations

import statistics as st
from dataclasses import replace

import model
from validation import presets as P
from validation.extended import nemo_rl as N
from validation.extended import anchors as X


def _err(pred, pub):
    return (pred - pub) / pub * 100


def section(title):
    print("\n" + "=" * 100 + f"\n  {title}\n" + "=" * 100)


def olmo_tulu():
    section("New full-step anchors: OLMo 3 Think RL (dense, fully async) and Tulu 3 405B (per stage)")
    for f in (X.olmo3_32b, X.olmo3_7b):
        sc = f()
        pub = sc.published
        for lab, er in (("E[R] 14,628", X.OLMO_MEAN_GEN), ("E[R] -30%", 0.7 * X.OLMO_MEAN_GEN), ("E[R] +30%", 1.3 * X.OLMO_MEAN_GEN)):
            r = model.simulate(replace(sc, rl=replace(sc.rl, response_len_mean=er)))
            rng = f"{pub['t_step_lo']:.0f}-{pub['t_step_hi']:.0f}" if "t_step_lo" in pub else f"<= {pub['t_step']:.0f}"
            extra = (f" | vs fn.41 1,000 s: {_err(r.t_step, pub['t_step_footnote41']):+.0f}%" if "t_step_footnote41" in pub else "")
            print(f"  {sc.model.name:20s} {lab:12s} model {r.t_step:6.0f} s ({r.bottleneck:15s}) "
                  f"pub {rng} s -> {_err(r.t_step, pub['t_step']):+4.0f}%{extra}   "
                  f"rollout {r.stages['rollout+verify']:.0f} s, update {r.t_update:.0f} s")
    sc = X.tulu3_405b()
    r = model.simulate(sc)
    pub = sc.published
    print(f"  Tulu 3 405B stages: rollout {r.ro.t_rollout:.0f} s vs ~550 ({_err(r.ro.t_rollout, 550):+.0f}%); "
          f"broadcast {r.t_bc:.1f} s vs ~25; update {r.t_update:.0f} s vs ~1,500 "
          f"(implied learner MFU {sc.train_hw.mfu * r.t_update / pub['t_update']:.3f}; 8B value model not modelled)")
    for p_len in X.TULU_PROMPT_RANGE:
        rp = model.simulate(replace(sc, rl=replace(sc.rl, prompt_len=p_len)))
        print(f"    prompt {p_len:4d} tok: rollout {rp.ro.t_rollout:4.0f} s ({_err(rp.ro.t_rollout, 550):+.0f}%, "
              f"decode efficiency {rp.ro.t_rollout / 550:.2f})")


def intellect3_fix():
    section("INTELLECT-3 (GLM-4.5-Air MoE) with and without the expert-touch decode read")
    sc = P.intellect3()
    for fix in (False, True):
        r = model.simulate(sc if fix else replace(sc, model=replace(sc.model, p_routed=0.0, n_experts=0, experts_per_tok=0)))
        print(f"  {'expert-touch ' if fix else 'p_active-only'}  t_step {r.t_step:6.0f} s vs 1,500 ({_err(r.t_step, 1500):+.0f}%), bottleneck "
              f"{r.bottleneck}; rollout {r.stages['rollout+verify']:.0f} s, update {r.t_update:.0f} s, "
              f"seqs/wave {r.ro.seqs_per_wave:.0f}")


def components():
    section("Component anchors")
    print("  Decode at concurrency 1 (model: weight + KV read over pooled HBM bandwidth, bw_eff 0.85):")
    for a in X.DECODE_ANCHORS:
        ro = model.rollout_terms(X.decode_scenario(a))
        tok_s = a["out"] / (ro.t_decode + ro.t_inf_attn)
        print(f"    {a['name']:40s} model {tok_s:5.0f} tok/s | published {a['pub']:5.0f} -> efficiency {a['pub'] / tok_s:.2f}")
    print("  Weight broadcast (effective rate = bytes / time; link utilisation where the link is known):")
    for b in X.BROADCAST_ANCHORS:
        rate = b["bytes"] / b["t"]
        util = f"utilisation {rate / b['link']:.2f}" if b["link"] else ""
        print(f"    {b['name']:58s} {b['t']:7.1f} s  {rate * 8 / 1e9:8.2f} Gb/s  {util}")


def intellect2_ratio():
    section("INTELLECT-2: the paper's ~4.5x inference:training ratio (Sec. 4.2) is not reproduced")
    for t in ("short", "long"):
        r = model.simulate(P.intellect2(t))
        print(f"  {t:5s}: model inf:train FLOP ratio {r.flop_ratio:.2f}x, GPU-time ratio {r.gputime_ratio:.2f}x "
              "(not used as an anchor)")


def scorecard():
    section("Scorecard: full-step anchors (point prediction vs published step time)")
    out = []
    for lab, sc in P.published_runs():
        if not sc.published or "t_step" not in sc.published:
            continue
        r = model.simulate(sc)
        out.append((lab.replace("\n", " "), "MoE" if sc.model.is_moe else "dense", r.t_step, sc.published["t_step"], "existing"))
    for r_, rec in N.rows():
        if not rec["async_grpo"]:
            continue
        t, _, _ = N.predict(r_, rec)
        out.append((f"NeMo-RL {r_['table']} {r_['model']} {r_['policy']} {int(r_['gpus'])}",
                    "MoE" if N.MODEL[r_["model"]].is_moe else "dense", t, r_["step_s"], "NeMo-RL"))
    for lab, cls, t, pub, src in out:
        print(f"  {lab:52s} {cls:5s} model {t:7.0f} s  pub {pub:7.0f} s  {_err(t, pub):+5.0f}%   {src}")
    for cls in ("dense", "MoE"):
        e = [_err(t, pub) for _, c, t, pub, _ in out if c == cls]
        within = sum(abs(x) <= 25 for x in e)
        print(f"  {cls:5s}: n={len(e)}, median {st.median(e):+.0f}%, |err| <= 25% for {within}/{len(e)}, "
              f"model faster than published for {sum(x < 0 for x in e)}/{len(e)}")
    print("  Not in the medians: OLMo 3 (published step ambiguous; sliding-window attention not modelled) and")
    print("  Tulu 3 405B (per-stage times only) -- see the section above.")


if __name__ == "__main__":
    section("NeMo-RL v0.8.0 GRPO performance summary")
    N.report()
    N.drift_report()
    olmo_tulu()
    intellect3_fix()
    components()
    intellect2_ratio()
    scorecard()
