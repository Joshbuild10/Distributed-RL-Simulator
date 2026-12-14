"""Draft validation figure (not in the main chart set; the NeMo-RL rows are main chart 1d).

    python -m validation.extended.figures [OUT_DIR]     # default paper/evidence/figs (gitignored)

  val_scatter   predicted vs published step time for every full-step anchor (log-log, y = x, +-25 % band;
                whiskers = 90 % Monte-Carlo interval, or the published range for OLMo 3)
"""
from __future__ import annotations

import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import model
from analysis.theme import THEMES, rc
from validation import presets as P
from validation.uncertainty import mc_step_time
from validation.extended import anchors as X, nemo_rl as N

T = THEMES["light"]
SOURCE_MARK = {"original": "o", "NeMo-RL v0.8": "s", "OLMo 3": "D"}
CLASS_COLOUR = {"dense": T["s1"], "MoE": T["s2"]}


def scatter(ax):
    pts = []
    for lab, sc in P.published_runs():
        if not sc.published or "t_step" not in sc.published:
            continue
        mc = mc_step_time(sc)
        pts.append(dict(src="original", cls="MoE" if sc.model.is_moe else "dense", pub=sc.published["t_step"],
                        pred=mc["mean"], lo=mc["p5"], hi=mc["p95"], label=lab.replace("\n", " ")))
    for p in N.offpolicy():
        if not p["stale"]:
            pts.append(dict(src="NeMo-RL v0.8", cls="MoE" if p["moe"] else "dense", pub=p["pub"], pred=p["pred"],
                            lo=p["lo"], hi=p["hi"]))
    sc = X.olmo3_32b()
    pts.append(dict(src="OLMo 3", cls="dense", pub=sc.published["t_step"], pred=model.simulate(sc).t_step,
                    xlo=sc.published["t_step_lo"], xhi=sc.published["t_step_hi"], label="OLMo 3 32B"))
    lim = (5, 3000)
    ax.fill_between(lim, [lim[0] * 0.75, lim[1] * 0.75], [lim[0] * 1.25, lim[1] * 1.25], color=T["grid"], lw=0)
    ax.plot(lim, lim, color=T["spine"], lw=0.8, zorder=1)
    for p in pts:
        c = CLASS_COLOUR[p["cls"]]
        if "lo" in p:
            ax.plot([p["pub"]] * 2, [p["lo"], p["hi"]], color=c, lw=0.8, alpha=0.7, zorder=2)
        if "xlo" in p:
            ax.plot([p["xlo"], p["xhi"]], [p["pred"]] * 2, color=c, lw=0.8, alpha=0.7, zorder=2)
        ax.scatter(p["pub"], p["pred"], marker=SOURCE_MARK[p["src"]], s=26, color=c, edgecolor=T["bg"], lw=0.5, zorder=3)
        if p.get("label") in ("OLMo 3 32B", "AReaL 7B", "AReaL 32B"):
            ax.annotate(p["label"], (p["pub"], p["pred"]), xytext=(4, -3), textcoords="offset points", fontsize=6,
                        color=T["muted"])
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel="published step time (s)",
           ylabel="predicted step time (s)")
    ax.grid(True, which="major", axis="both")
    errs = [(p["pred"] / p["pub"] - 1) * 100 for p in pts]
    faster = sum(e < 0 for e in errs)
    ax.text(0.02, 0.97, f"n = {len(pts)}; median error {st.median(errs):+.0f} %; model faster in {faster}/{len(pts)}\n"
            "shaded: within ±25 %; whiskers: 90 % Monte-Carlo interval / published range",
            transform=ax.transAxes, va="top", fontsize=6.5, color=T["muted"])
    h = [plt.Line2D([], [], marker=m, ls="", color=T["muted"], label=s) for s, m in SOURCE_MARK.items()]
    h += [plt.Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in CLASS_COLOUR.items()]
    ax.legend(handles=h, loc="lower right", frameon=False, ncol=2)


def main(out=os.path.join("paper", "evidence", "figs")):
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update(rc("light"))
    for name, size, draw in (("val_scatter", (4.2, 4.0), lambda f: scatter(f.subplots())),):
        fig = plt.figure(figsize=size, layout="constrained")
        draw(fig)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200)
        plt.close(fig)
        print("wrote", os.path.join(out, name + ".png"))


if __name__ == "__main__":
    main(*sys.argv[1:])
