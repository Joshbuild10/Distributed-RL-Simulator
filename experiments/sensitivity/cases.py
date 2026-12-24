"""Cases behind the paper's sensitivity tables: one assumption at a time, joint cases, and extra scenarios, for a dense
and an MoE model. The dense rows match figure 4a (analysis/figures/sensitivity.py), which tables.py checks.

    python experiments/sensitivity/cases.py        # all cases in parallel -> results/cases.csv

Default: Llama-3.1-405B, 65,536 rollouts, 20k tokens, 1 Gbps, 16x, k = 2, 1.5M H100s, 180 days.
Everything at the full 65,536-rollout batch, so a budget is reachable exactly when the ceiling exceeds it. (The paper's
Results scale the batch with the budget; Grok-4's batch is the same either way.)"""
import csv, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from analysis.scenarios import Options, scenario
from feasibility.solver import best_lag_split, evaluate, steps_and_c_rl
from specs import PenaltySpec
from dataclasses import replace
from feasibility.config import FeasConfig

# Long contexts: size KV slots for prompt + longest response, and don't share the prompt between rollouts (an agent's
# context is its own). The default solver sizes slots from the response alone, which only matters for long prompts.
_build = FeasConfig.build
def build(self, *a, **kw):
    s = _build(self, *a, **kw)
    if self.prompt_len > 1000:
        s = replace(s, rl=replace(s.rl, max_response_len=int(self.prompt_len + 2 * self.er), prefix_caching=False))
    return s
FeasConfig.build = build

W = 180 * 86400
FP8 = dict(b_weights_inf=1, b_kv=1, inf_flop_mult=2)                       # hardware bound: 2x
FP8_M = dict(b_weights_inf=1, b_kv=1, inf_flop_mult=1.5, inf_bw_mult=.75)   # measured: 1.5x (reads halve, x0.75)
MOE = dict(model="Llama4-402B-A17B")
PESS = dict(mfu_train=.2, mfu_inf=.15, hbm_mult=.85, inf_bw_mult=.5, wan_mbps=700., compression=4., grad_compression=50.)
OPT = dict(FP8_M, inf_bw_mult=1.5, compression=80.)                        # FP8 (x0.75) with speculative decoding (x2)
# The table and chart: every assumption alone, then together. Run for both models ("moe/" prefix).
TABLE = {
 "default": ({}, 2),
 "mfu/pess": (dict(mfu_train=.2, mfu_inf=.15), 2), "hbm/pess": (dict(hbm_mult=.85), 2),
 "decode/0.75x": (dict(inf_bw_mult=.75), 2), "decode/pess 0.5x": (dict(inf_bw_mult=.5), 2), "decode/opt 2x": (dict(inf_bw_mult=2.), 2),
 "link/pess 70%": (dict(wan_mbps=700.), 2),
 "weight comp/pess 4x": (dict(compression=4.), 2), "weight comp/opt 80x": (dict(compression=80.), 2),
 "grad comp/pess 50x": (dict(grad_compression=50.), 2),
 "staleness/pess k=1": ({}, 1), "staleness/opt k=16": ({}, 16), "FP8/opt 1.5x": (FP8_M, 2),
 "joint/all pess": (PESS, 1), "joint/all opt": (OPT, 16),
 "length/10k": (dict(er=10_000.), 2), "length/50k": (dict(er=50_000.), 2), "omega/1": (dict(omega=1.), 2), "omega/3": (dict(omega=3.), 2),
}
EXTRA = {
 "grad comp/32x": (dict(grad_compression=32.), 2), "grad comp/30x": (dict(grad_compression=30.), 2),   # below 32x it limits the default
 "joint/all opt, grad 50x": (dict(OPT, grad_compression=50.), 16),
 "FP8/2x": (dict(b_weights_inf=1, b_kv=1, inf_flop_mult=2), 2), "FP8/measured decode": (dict(FP8, inf_bw_mult=.54), 2),
 "FP8/measured decode low": (dict(FP8, inf_bw_mult=.41), 2), "staleness/k=6": ({}, 6), "staleness/k=8": ({}, 8),
 # joint changes by kind (dual_panel.py), and the k = 2 route to the gradient-sync cap
 "group/compute pess": (dict(mfu_train=.2, mfu_inf=.15, hbm_mult=.85, inf_bw_mult=.5), 2),
 "group/comms pess": (dict(wan_mbps=700., compression=4., grad_compression=50.), 2),
 "group/rollouts opt": (dict(FP8_M, inf_bw_mult=1.5), 2), "group/rollouts + 80x opt": (OPT, 2),
 "comp 80x": (dict(compression=80.), 2), "50k 80x": (dict(er=50_000., compression=80.), 2),
 "40k context + 10k": (dict(prompt_len=40_000, er=10_000.), 2), "40k context + 10k 80x": (dict(prompt_len=40_000, er=10_000., compression=80.), 2),
}
CASES = {**TABLE, **EXTRA, **{f"moe/{n}": (dict(MOE, **ex), k) for n, (ex, k) in {**TABLE, **EXTRA}.items()}}
BUDGETS = {"1e25": 1e25, "2.5e26": 2.5e26}

def ceiling(ex, k):
    b = best_lag_split(scenario(Options(batch_mode="flat"), "decentralised", **ex), k)
    if b is None: return None
    r = b["result"]; steps, c = steps_and_c_rl(r, W)
    return dict(ceiling=c, steps=steps, gpus=r["gpus"], t_step=r["t_step"], t_rollout=r["t_rollout"], t_update=r["t_update"],
                t_broadcast=r["t_broadcast"], binds=r["bottleneck"], split=f"{b['k_rollout']}/{b['k_broadcast']}")

def min_gpus(ex, k, budget):
    b = best_lag_split(scenario(Options(batch_mode="flat"), "decentralised", target_c_rl=budget, **ex), k, solve=lambda c: evaluate(c, W),
                       score=lambda e: e["gpus"] if e["feasible"] else float("inf"))
    return b["result"]["gpus"] if b else None

def job(a):
    name, what = a; ex, k = CASES[name]; t = time.time()
    try: v = ceiling(ex, k) if what == "ceiling" else min_gpus(ex, k, BUDGETS[what])
    except Exception as e: v = f"ERR {e!r}"[:80]
    return name, what, v, time.time() - t

if __name__ == "__main__":
    if len(sys.argv) > 2: CASES = {n: v for n, v in CASES.items() if sys.argv[2] in n}   # quick subset: subset.csv
    jobs = [(n, w) for n in sorted(CASES, key=lambda n: -CASES[n][1]) for w in ("ceiling", *BUDGETS)]
    out = {n: {} for n in CASES}
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        for n, w, v, dt in p.map(job, jobs, chunksize=1):
            out[n][w] = v
            if w == "ceiling": out[n]["sec"] = round(dt, 1)
    (ROOT / "experiments/sensitivity/results").mkdir(exist_ok=True)
    OUT = "cases.csv" if len(sys.argv) < 3 else "subset.csv"
    cols = ["ceiling", "steps", "gpus", "t_step", "t_rollout", "t_update", "t_broadcast", "binds", "split"]
    with open(ROOT / "experiments/sensitivity/results" / OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["case", *cols, *(f"gpus_{b}" for b in BUDGETS)])
        for n, d in out.items():
            c = d["ceiling"] if isinstance(d["ceiling"], dict) else {}
            w.writerow([n, *(c.get(x, d["ceiling"] if x == "ceiling" else "") for x in cols), *(d[t] if d[t] else "infeasible" for t in BUDGETS)])
            g = lambda x: f"{x:,}" if isinstance(x, int) else str(x or "inf")
            print(f"{n:34s}", f"{c['ceiling']:.3g} {c['t_step']:.0f}s {c['gpus']/1e3:.0f}k {c['binds']}" if c else d["ceiling"], "|", " | ".join(g(d[t]) for t in BUDGETS), f"({d['sec']}s)")
