"""Does the version chain (RESULTS finding 10) hold in our own runs? Uses only archived timers, no model.py.

For every async run: G = the batch's slowest trajectory, U = logprobs + policy training, B = weight sync, o = other
trainer overhead, k = NeMo's max_trajectory_age_steps. Compared with the measured mean step time:
    chain:  max(U + B + o, (B + G + U + o) / (k + 1))
    old:    max(U + B + o, G / k)                          (model.py before the chain, k_b = 1, k_r = k)
B is 0.1-1.2 s here, so this tests the chain's structure, not a large broadcast. G is measured under each run's own
load, so in full-generator runs it already contains the queueing: this checks the schedule, it doesn't predict G.
Run: python experiments/runpod/chain_measured.py
"""
import json
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data"
T = "timing/train/"


def load(p):
    d = {}
    for line in p.read_text().splitlines():
        r = json.loads(line)
        d.setdefault(r["tag"], {})[r["step"]] = r["value"]
    return d


def main():
    print(f"{'run':<12}{'k':>3}{'steps':>6}{'G':>8}{'U':>7}{'B':>6}{'o':>5}{'measured':>10}{'chain':>8}{'old':>8}"
          f"{'chain/meas':>12}{'old/meas':>10}  chain binds")
    err = {True: ([], []), False: ([], [])}
    for f in sorted(DATA.glob("*/metrics.jsonl")):
        run = f.parent.name
        d, k = load(f), json.loads((f.parent / "run.json").read_text()).get("max_age", 1)
        step, traj = d.get(T + "total_step_time", {}), d.get("train/trajectory_duration_s/max", {})
        steps = [s for s in sorted(step) if s >= max(3, k + 2) and s in traj]      # full-age steps only
        if run.startswith("qs") or len(steps) < 3:                                 # synchronous controls
            continue
        m = lambda tag: mean(d.get(tag, {}).get(s, 0.0) for s in steps)
        P, G, B = m(T + "total_step_time"), m("train/trajectory_duration_s/max"), m(T + "weight_sync")
        U = m(T + "policy_training") + m(T + "policy_and_reference_logprobs")
        o = P - U - B - m(T + "exposed_generation")
        trainer = U + B + o
        chain, old = max(trainer, (B + G + U + o) / (k + 1)), max(trainer, G / k)
        binds = chain > trainer
        err[binds][0].append(chain / P - 1)
        err[binds][1].append(old / P - 1)
        print(f"{run:<12}{k:>3}{len(steps):>6}{G:>8.1f}{U:>7.1f}{B:>6.2f}{o:>5.1f}{P:>10.1f}{chain:>8.1f}{old:>8.1f}"
              f"{chain / P:>12.2f}{old / P:>10.2f}  {'yes' if binds else ''}")
    for binds, (c, o) in err.items():
        print(f"\n{'chain binds' if binds else 'trainer binds'} ({len(c)} runs): chain error {min(c):+.0%} to {max(c):+.0%}, "
              f"median |.| {median(map(abs, c)):.1%}; old formula {min(o):+.0%} to {max(o):+.0%}, "
              f"median |.| {median(map(abs, o)):.1%}")
    for run in ("ks1", "ks1-r", "ks2"):
        t = load(DATA / run / "metrics.jsonl")[T + "total_step_time"]
        print(f"{run} step times (s): {' '.join(f'{t[s]:.0f}' for s in sorted(t))}")


if __name__ == "__main__":
    main()
