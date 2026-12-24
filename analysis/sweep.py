"""
sweep.py -- One engine for every chart and table: expand axes into points, evaluate each once
(cached), return a tidy DataFrame with one row per point. Renderers only ever see frames.

    df = sweep({"target": TARGETS, "window_d": [90, 180]},
               lambda p: min_gpus(scenario(opts, target=p["target"]), p["window_d"]))

Every metric returns the same three plotting columns, so any renderer can draw any metric:
    value     the number plotted; NaN when the point misses its criterion
    fallback  drawn hollow instead (e.g. the fewest GPUs within 1% of the fastest achievable wall-clock)
    note      short text for a hollow or missing bar ("173 d", "no-fit", "unbounded")
plus metric-specific columns (wall_d, bottleneck, eta, ...) that tables use.
"""
import itertools
import math
import threading

import pandas as pd

from feasibility import (evaluate, max_compute_operating_point, steps_and_c_rl, best_lag_split, best_lag_evaluate,
                         with_cfg, required_bcast_mbps)
from specs import AlgoSpec
from . import cache
from .spec import fmt_duration

DAY = 86400
NAN = float("nan")
_cache = None                                   # loaded from disk on first use (cache.py)
_new = {}
_lock = threading.Lock()                        # the explorer runs scripts on several threads at once


def cached(fn, cfg, *args):
    """fn(cfg, *args) computed once per (fn, config, args), across builds too. FeasConfig's repr is a
    complete, deterministic description of it, so it doubles as the key. Thread-safe; two threads
    missing the same key may both compute it, which is harmless (results are deterministic)."""
    global _cache
    key = (fn.__name__, repr(cfg), args)
    with _lock:
        if _cache is None:
            _cache = cache.load_results()
        if key in _cache:
            return _cache[key]
    val = fn(cfg, *args)                         # outside the lock: solver calls can take seconds
    with _lock:
        _cache[key] = _new[key] = val
    return val


def flush():
    """Persist the results computed since the last flush."""
    global _new
    with _lock:
        batch, _new = _new, {}                   # swap, so other threads never see it mid-write
    cache.save_results(batch)


def sweep(axes, point_fn):
    """Cartesian product over `axes` ({name: iterable}); one row per point: its axis values plus
    point_fn(point). Axis columns become ordered categoricals in sweep order."""
    names = list(axes)
    rows = [{**p, **point_fn(p)} for p in (dict(zip(names, v)) for v in itertools.product(*axes.values()))]
    df = pd.DataFrame(rows)
    for name, vals in axes.items():
        df[name] = pd.Categorical(df[name], categories=list(dict.fromkeys(vals)), ordered=True)
    return df


def _plot(value=NAN, fallback=NAN, note=None):
    return dict(value=value, fallback=fallback, note=note)


# --- best split of the staleness budget -----------------------------------------------------------
def best_split(cfg, solve=max_compute_operating_point, score=lambda op: op["t_step"]):
    """best_lag_split at cfg's own maximum staleness (2 by default). A config that is on-policy, or sets
    k_broadcast or k_rollout itself, keeps them."""
    if (cfg.k_broadcast, cfg.k_rollout) == (1, 1):
        return best_lag_split(cfg, AlgoSpec(staleness=cfg.staleness).max_lag, solve, score)
    res = solve(cfg)
    return None if res is None else dict(k_rollout=cfg.k_rollout, k_broadcast=cfg.k_broadcast, result=res)


def _evaluate_split(cfg, window_s):
    """evaluate at its best split: the fewest GPUs that make the window, else within 1% of the fastest."""
    if (cfg.k_broadcast, cfg.k_rollout) == (1, 1):
        return best_lag_evaluate(cfg, AlgoSpec(staleness=cfg.staleness).max_lag, window_s)
    return dict(k_rollout=cfg.k_rollout, k_broadcast=cfg.k_broadcast, result=evaluate(cfg, window_s))


# --- metrics ------------------------------------------------------------------------------------
def min_gpus(cfg, window_d):
    """Minimum GPUs to finish cfg's target in window_d. A miss keeps the fewest GPUs within 1% of the fastest
    achievable wall-clock (solver.NEAR_FASTEST) as a hollow fallback, labelled with that fastest wall-clock.
    The other columns describe the cluster drawn, so its wall_d is up to 1% above fastest_d."""
    best = cfg and cached(_evaluate_split, cfg, window_d * DAY)
    if not best:
        return {**_plot(note="no-fit"), "status": "nofit"}
    ev = best["result"]
    r = ev["r"]
    common = dict(gpus=ev["gpus"], wall_d=ev["wall_d"], train_frac=ev["frac"], bottleneck=ev["bottleneck"],
                  steps=ev["steps"], cost=ev["cost"], pct_stock=ev["pct_stock"], eta=ev["eta"],
                  t_step=r.t_step, t_update=r.t_update, t_rollout=r.stages["rollout+verify"], t_bc=r.t_bc,
                  k_rollout=best["k_rollout"], k_broadcast=best["k_broadcast"])
    if ev["feasible"]:
        return {**_plot(value=ev["gpus"]), "status": "ok", **common}
    return {**_plot(fallback=ev["gpus"], note=fmt_duration(ev["fastest_s"])), "status": "infeas", **common,
            "fastest_d": ev["fastest_d"]}


def max_compute(cfg, stock, window_d):
    """Max RL compute a stock can spend in window_d at its fastest split, net of failure downtime."""
    best = cached(best_split, with_cfg(cfg, stock_gpus=stock))
    if best is None:
        return {**_plot(note="no-fit"), "status": "nofit"}
    op = best["result"]
    steps, c_rl = steps_and_c_rl(op, window_d * DAY)
    return {**_plot(value=c_rl), "status": "ok", "gpus_used": op["gpus"], "steps": steps,
            "t_step": op["t_step"], "t_update": op["t_update"], "t_rollout": op["t_rollout"],
            "t_bc": op["t_broadcast"], "mfu": op["mfu_hw"], "bottleneck": op["bottleneck"],
            "train_frac": op["frac"], "eta": op["eta"], "quality_adjusted": c_rl * op["eta"],
            "k_rollout": best["k_rollout"], "k_broadcast": best["k_broadcast"]}


def max_compute_lag(cfg, stock, window_d, max_lag):
    """max_compute at maximum staleness max_lag. 0 is on-policy: serial stages, no pipelining."""
    k = dict(k_broadcast=0, staleness=None) if max_lag == 0 else dict(k_broadcast=1, staleness=max_lag)
    return max_compute(with_cfg(cfg, k_rollout=1, **k), stock, window_d)


def required_link(cfg, window_d):
    """Slowest link x broadcast compression (Mbps at 1x) that keeps the WAN off the critical path."""
    mbps, ev = cached(required_bcast_mbps, cfg, window_d * DAY)
    if mbps is None or not math.isfinite(mbps):
        return {**_plot(note="unbounded" if ev["runnable"] else "no-fit"), "status": "nofit"}
    return {**_plot(value=mbps), "status": "ok", "bottleneck": ev["bottleneck"]}
