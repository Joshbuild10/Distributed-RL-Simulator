"""
Section 4 -- how far the maximum RL compute moves when the threat model's assumptions do: one at a time,
all together, and drawn at random (Monte Carlo), at the full stock (4a) and across GPU stocks (4b); then
grouped by stage of the RL step (4c) and by what a policy could target (4d).

Every point uses the full batch, so a budget is reachable exactly when the maximum exceeds it.
"""
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from ..scenarios import TARGETS, scenario
from ..spec import Fig, register, stock_label
from ..sweep import max_compute, min_gpus
from .feasibility import target_refs

WINDOW_D = 180
BUDGET = "Grok-4"
DRAWS = 240                                            # Monte Carlo draws per set in 4a
BAND_DRAWS = 80                                        # ... and per stock in 4b
BAND_STOCKS = (1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_500_000)

# The tested range of each input. The first four scale the config's own value; the rest replace it.
RANGES = {
    "mfu": (0.5, 1.0, "lin"), "hbm": (0.85, 1.0, "lin"), "decode": (0.5, 1.0, "lin"), "link": (0.70, 1.0, "lin"),
    "weight_comp": (4, 80, "log"), "grad_comp": (50, 150, "log"), "staleness": (1, 16, "log"),
    "fp8": (0, 1, "coin"), "spec_dec": (0, 1, "coin"),
    "er": (10_000, 50_000, "log"), "omega": (1.0, 3.0, "lin"),
}
EFFICIENCIES = ("mfu", "hbm", "decode", "link")
METHODS = ("weight_comp", "grad_comp", "staleness", "fp8", "spec_dec")
WORKLOAD = ("er", "omega")
SETS = {"Efficiencies": EFFICIENCIES, "+ evader's methods": EFFICIENCIES + METHODS,
        "+ workload": EFFICIENCIES + METHODS + WORKLOAD}

PESSIMISTIC = {n: RANGES[n][0] for n in EFFICIENCIES + ("weight_comp", "grad_comp", "staleness")}
OPTIMISTIC = dict(weight_comp=80, staleness=16, fp8=1, spec_dec=1)
# (label, pessimistic inputs, optimistic inputs); None = not tested in that direction
ONE_AT_A_TIME = (
    ("MFU: halved", dict(mfu=0.5), None),
    ("Usable HBM: 85%", dict(hbm=0.85), None),
    ("Decoding speed: 0.5\u00d7 / 2\u00d7", dict(decode=0.5), dict(spec_dec=1)),
    ("Link utilisation: 70%", dict(link=0.70), None),
    ("Weight compression: 4\u00d7 / 80\u00d7", dict(weight_comp=4), dict(weight_comp=80)),
    ("Gradient compression: 50\u00d7", dict(grad_comp=50), None),
    ("Maximum staleness: 1 / 16", dict(staleness=1), dict(staleness=16)),
    ("FP8: 1.5\u00d7 faster rollouts", None, dict(fp8=1)),
)
WORKLOADS = (("Response length: 10k / 50k", dict(er=10_000), dict(er=50_000)),
             ("Oversampling ratio: 1 / 3", dict(omega=1.0), dict(omega=3.0)))

# Grouped assumptions, (label, pessimistic, optimistic). "mfu_train" and "mfu_inf" split "mfu" by stage.
STAGES = (                                             # the stages of T_step in the paper's Methodology
    ("Rollout generation", dict(mfu_inf=0.5, hbm=0.85, decode=0.5), dict(fp8=1, spec_dec=1)),
    ("Weight update", dict(mfu_train=0.5), None),
    ("Weight broadcast", dict(weight_comp=4, link=0.70), dict(weight_comp=80)),
    ("Gradient synchronisation", dict(grad_comp=50), None),
    ("Maximum staleness", dict(staleness=1), dict(staleness=16)),
    ("All together", PESSIMISTIC, OPTIMISTIC),
)
POLICY_TARGETS = (
    ("Chips", dict(mfu=0.5, hbm=0.85, decode=0.5), None),
    ("Network", dict(link=0.70), None),
    ("Evader's algorithms", dict(weight_comp=4, grad_comp=50, staleness=1), OPTIMISTIC),
    ("All together", PESSIMISTIC, OPTIMISTIC),
)


def config(opts, **v):
    """The decentralised threat model at the full batch, with the inputs `v` (names in RANGES, or mfu_train /
    mfu_inf) changed."""
    c = scenario(replace(opts, batch_mode="flat"), "decentralised", target=BUDGET)
    out = {}
    if "mfu" in v:
        out.update(mfu_train=c.mfu_train * v["mfu"], mfu_inf=c.mfu_inf * v["mfu"])
    for stage in ("mfu_train", "mfu_inf"):
        if stage in v:
            out[stage] = getattr(c, stage) * v[stage]
    if "hbm" in v:
        out["hbm_mult"] = c.hbm_mult * v["hbm"]
    if "link" in v:
        out["wan_mbps"] = c.wan_mbps * v["link"]
    decode = c.inf_bw_mult * v.get("decode", 1.0)
    if v.get("spec_dec"):                              # speculative decoding: 2x the decoding speed
        decode *= 2
    if v.get("fp8"):                                   # half the bytes to store, read and broadcast; measured 1.5x
        decode *= 0.75                                 #   overall, so reads speed up by 2 x 0.75
        out.update(b_weights_inf=1, b_kv=1, inf_flop_mult=c.inf_flop_mult * 1.5)
    if decode != c.inf_bw_mult:
        out["inf_bw_mult"] = decode
    for name, fld in (("weight_comp", "compression"), ("grad_comp", "grad_compression"), ("staleness", "staleness"),
                      ("er", "er"), ("omega", "omega")):
        if name in v:
            out[fld] = v[name]
    return replace(c, **out)


def draws(names, n=None, seed=0):
    """n Latin hypercube draws of the inputs in `names`. Every set shares one hypercube, so sets are nested."""
    n = n or DRAWS
    rng = np.random.default_rng(seed)
    u = (np.stack([rng.permutation(n) for _ in RANGES], 1) + rng.random((n, len(RANGES)))) / n
    def value(name, x):
        lo, hi, scale = RANGES[name]
        if scale == "coin":
            return int(x > 0.5)
        v = float(lo * (hi / lo) ** x if scale == "log" else lo + x * (hi - lo))
        return int(min(hi, max(lo, round(v)))) if name == "staleness" else v
    return [{m: value(m, x) for m, x in zip(RANGES, row) if m in names} for row in u]


def monte_carlo(opts, names, stock=None, n=None):
    """One row per draw: its inputs, maximum compute (0 if the run can't start), steps and bottleneck."""
    rows = []
    for v in draws(names, n):
        c = config(opts, **v)
        m = max_compute(c, stock or c.stock_gpus, WINDOW_D)
        ok = m["status"] == "ok"
        rows.append(dict(v, value=m["value"] if ok else 0.0, steps=m.get("steps", 0), gpus=m.get("gpus_used", 0),
                         bottleneck=m.get("bottleneck")))
    return pd.DataFrame(rows)


@register("sensitivity_ranges", "4")
def sensitivity_ranges(opts):
    base = config(opts)
    peak = lambda v: max_compute(config(opts, **v), base.stock_gpus, WINDOW_D)["value"]
    default = peak({})

    def gpus(v):
        g = min_gpus(config(opts, **v), WINDOW_D)
        if g["status"] != "ok":
            return "\u2013"
        return f"{g['value'] / 1e3:.0f}k" if g["value"] >= 9_950 else f"{g['value']:,}"

    def bar(group, label, pess, opt):
        sides = [v for v in (pess, opt) if v is not None]
        return dict(group=group, row=label, lo=peak(pess) if pess is not None else math.nan, value=default,
                    hi=peak(opt) if opt is not None else math.nan, side=" / ".join(map(gpus, sides)))
    singles = [bar("One assumption at a time", *r) for r in ONE_AT_A_TIME]
    span = lambda r: abs(math.log(np.nanmax([r["hi"], default]) / np.nanmin([r["lo"], default])))
    rows = [dict(group="", row="Default", value=default, side=gpus({}))]
    rows += sorted(singles, key=span, reverse=True)
    rows.append(bar("All together", "All pessimistic / all optimistic", PESSIMISTIC, OPTIMISTIC))
    rows += [bar("Workload", *r) for r in WORKLOADS]
    for label, names in SETS.items():
        c = monte_carlo(opts, names)["value"].to_numpy()
        lo, q25, mid, q75, hi = np.percentile(c, [5, 25, 50, 75, 95])
        rows.append(dict(group="Monte Carlo: median, 50% and 90% ranges", row=label, lo=lo, q25=q25, value=mid, q75=q75,
                         hi=hi, side=f"{np.mean(c >= TARGETS[BUDGET]):.0%} of draws"))
    return Fig("4a", f"Maximum RL compute under other assumptions ({stock_label(base.stock_gpus)}-GPU stock, "
                     f"{WINDOW_D} days)", "ranges", pd.DataFrame(rows), x="row", series="group", fmt="sci",
               xlabel=f"Maximum RL compute in {WINDOW_D} days (FLOP)", side_label=f"GPUs for\n{BUDGET}",
               labels=("Pessimistic for the evader", "Optimistic for the evader"),
               caption=f"Each bar changes one assumption from the default; pairs of GPU counts follow the order of the "
                       f"label, and a dash means {BUDGET} is infeasible. The Monte Carlo rows draw every input "
                       f"independently over its range ({DRAWS} draws each) and list the share of draws that reach "
                       f"{BUDGET}. The ranges are plausible values, not probabilities. Batch: 65,536 throughout.")


@register("sensitivity_stock", "4")
def sensitivity_stock(opts):
    cases = {"Default": {}, "All pessimistic": PESSIMISTIC, "All optimistic": OPTIMISTIC}
    names = SETS["+ evader's methods"]
    rows = []
    for s in BAND_STOCKS:                              # the percentiles sit on the default's rows
        ps = (5, 25, 50, 75, 95)
        q = np.percentile(monte_carlo(opts, names, s, BAND_DRAWS)["value"], ps)
        for c, v in cases.items():
            rows.append(dict(stock=s, case=c, value=max_compute(config(opts, **v), s, WINDOW_D)["value"],
                             **({f"p{p}": x for p, x in zip(ps, q)} if c == "Default" else {})))
    data = pd.DataFrame(rows)
    return Fig("4b", f"Maximum RL compute by GPU stock, with Monte Carlo ranges ({WINDOW_D} days)", "lines", data,
               x="stock", series="case", fmt="sci", xlabel="GPU stock",
               ylabel=f"Maximum RL compute in {WINDOW_D} days (FLOP)", x_fmt=stock_label, refs=target_refs()[-3:],
               bands=(("90% of draws", "p5", "p95"), ("50% of draws", "p25", "p75")), height=3.5,
               caption=f"The bands draw the efficiencies and the evader's methods at random, as in 4a ({BAND_DRAWS} draws at "
                       f"each stock, at a batch of 65,536). Assumptions shift the line at every stock; the plateau is "
                       f"set by communication, so extra GPUs do not lift it.")


def _describe(v):
    """The changed inputs as text for the data table: 'weight_comp=4, link=0.7'."""
    return ", ".join(f"{k}={x:g}" for k, x in v.items())


def _grouped(fig_id, title, opts, groups, caption):
    base = config(opts)
    rows = []
    for label, pess, opt in (("Default", {}, None),) + groups:
        for side, v in (("Pessimistic", pess), ("Optimistic", opt)):
            if v is None:
                continue
            m, g = max_compute(config(opts, **v), base.stock_gpus, WINDOW_D), min_gpus(config(opts, **v), WINDOW_D)
            rows.append(dict(row=label, side="" if label == "Default" else side, inputs=_describe(v), value=m["value"],
                             steps=m.get("steps"), gpus=g["value"] if g["status"] == "ok" else math.nan))
    return Fig(fig_id, title, "panels", pd.DataFrame(rows), x="row", series="side", fmt="sci",
               xlabel=f"Maximum RL compute in {WINDOW_D} days", right_label=f"GPUs needed for the {BUDGET} budget",
               labels=("Pessimistic", "Optimistic"), caption=caption)


@register("sensitivity_stages", "4")
def sensitivity_stages(opts):
    return _grouped("4c", "Sensitivity by stage of the RL step", opts, STAGES,
                    "Each row changes the assumptions of one stage (values in the data table). Losses in the two compute "
                    "stages cost GPUs; a slower broadcast or lower staleness lowers the maximum. FP8 is counted under rollouts but "
                    "also halves the broadcast; link utilisation is counted under the broadcast but also slows the "
                    "gradient synchronisation. No bar or label: not tested in that direction.")


@register("sensitivity_targets", "4")
def sensitivity_targets(opts):
    return _grouped("4d", "Sensitivity by what a policy could target", opts, POLICY_TARGETS,
                    "The same assumptions grouped by who or what sets them: chips (MFU, HBM, decoding), network (link "
                    "utilisation) and the evader's algorithms (compression, FP8, speculative decoding, staleness). Chips and "
                    "network are tested only downwards. These are losses in efficiency, not the effect of a specific policy.")
