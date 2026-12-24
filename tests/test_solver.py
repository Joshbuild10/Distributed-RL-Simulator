"""The feasibility solver: invariants at every operating point, and the headline numbers."""
import json
import math

import pytest

from feasibility import FeasConfig, evaluate, min_gpus_for_tsb, n_steps, optimal_split
from model import simulate
from specs import PenaltySpec
from tests import invariants as inv

QUICK = [(cfg, wd) for cfg in inv.grid(**inv.QUICK) for wd in inv.WINDOWS_D]
PENALTIES = {"off": None, "async": PenaltySpec(enabled=True), "relay": PenaltySpec(enabled=True, inf_mode="relay")}


@pytest.mark.parametrize("cfg,wd", QUICK, ids=lambda v: None if isinstance(v, int) else
                         f"{v.model.name}-{v.gpu}-n{v.gpus_per_node}-k{v.k_broadcast:g}-s{v.stock_gpus}")
def test_invariants_quick(cfg, wd):
    assert inv.check(cfg, wd) == []


@pytest.mark.slow
@pytest.mark.parametrize("penalty", list(PENALTIES), ids=str)
def test_invariants_full(penalty):
    n, fails = inv.invariants(PENALTIES[penalty])
    assert n == 864
    assert fails == [], "\n".join(fails[:20])


def test_golden():
    with open(inv.GOLDEN) as fh:
        was = json.load(fh)
    now = inv.headline()
    assert now == was, "headline numbers moved; if intended: python -m tests.invariants --write"


# The staleness limit binds in the first two, the last is on a link where a second trainer node slows the update.
SEARCHES = [dict(k_rollout=3, staleness=2), dict(staleness=1), dict(k_broadcast=0),
            dict(wan_mbps=100.0, compression=80.0, er=2000.0)]


@pytest.mark.parametrize("over", SEARCHES, ids=str)
def test_search_finds_the_optimum(over):
    """The solver tries few allocations, so check it against all of them: every trainer and inference size."""
    cfg = FeasConfig(target_c_rl=1e24, stock_gpus=2560, prompts_per_batch=32, **over)
    trainers = [*range(16, 128, 16), *range(128, 2560, 128)]
    runs = {(g + n): [] for g in trainers for n in range(16, 2560 - g + 1, 16)}
    for g in trainers:
        for n in range(16, 2560 - g + 1, 16):
            r = simulate(cfg.build(g, n))
            if r.mem.fits and r.ro.model_fits and math.isfinite(r.t_step):
                runs[g + n].append(r.t_step)
    fastest = {gpus: min(t) for gpus, t in runs.items() if t}
    assert optimal_split(cfg, 2560)[3].t_step == pytest.approx(min(fastest.values()), rel=1e-5)
    for slack in (1.05, 1.5, 3):
        tsb = slack * min(fastest.values())
        assert min_gpus_for_tsb(cfg, tsb)["gpus"] == min(g for g, t in fastest.items() if t <= tsb)
    # A window it can't make: the fewest GPUs within 1% of the fastest run.
    miss = evaluate(cfg, 0.5 * n_steps(cfg) * min(fastest.values()))
    assert not miss["feasible"] and miss["fastest_s"] == pytest.approx(n_steps(cfg) * min(fastest.values()), rel=1e-5)
    assert miss["gpus"] == min(g for g, t in fastest.items() if t <= 1.01 * min(fastest.values()))
