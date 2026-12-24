"""Off-policy staleness k: all stages overlap at k = 2 k_broadcast + k_rollout - 1; below that the version chain
(broadcast + one batch's generation + update within k + 2 - k_broadcast steps) can set the step."""
import pytest

from analysis.sweep import best_split, max_compute, min_gpus
from feasibility import (FeasConfig, best_lag_split, evaluate, lag_splits, max_compute_operating_point, per_step_flop,
                         with_cfg)
from model import simulate
from specs import AlgoSpec

BASE = FeasConfig(target_c_rl=2.5e25)
# The default config's 1M-GPU ceiling allocation: 244 trainer nodes (128 GPUs), 6,443 inference nodes (16 GPUs).
# One wave of ~15 sequences per node against a concurrency cap of 22.
CEIL = (244 * 128, 6443 * 16)


def _roll(cfg, n_train, n_inf):
    return simulate(with_cfg(BASE, **cfg).build(n_train, n_inf)).ro


def test_max_lag():
    assert AlgoSpec().max_lag == 2
    assert AlgoSpec(k_broadcast=4).max_lag == 8
    assert AlgoSpec(k_rollout=4).max_lag == 5
    assert AlgoSpec(staleness=1).max_lag == 1
    assert AlgoSpec(k_broadcast=0).max_lag == 0


def test_invalid_combinations():
    with pytest.raises(ValueError):
        AlgoSpec(k_broadcast=0, k_rollout=2)      # on-policy cannot pipeline
    with pytest.raises(ValueError):
        AlgoSpec(k_rollout=0.5)
    with pytest.raises(ValueError):
        lag_splits(0)
    with pytest.raises(ValueError):
        AlgoSpec(k_rollout=3, staleness=1)


def test_lag_splits():
    assert lag_splits(1) == [(1, 1), (2, 1)]
    assert lag_splits(2) == [(1, 1), (2, 1), (3, 1), (1, 2), (2, 2)]     # (1, 1), the default, is full overlap


def test_version_chain():
    sim = lambda **kw: simulate(with_cfg(BASE, **kw).build(*CEIL))
    full, two, one = sim(), sim(staleness=2), sim(staleness=1)
    assert two.t_step == full.t_step == max(full.stages.values())
    assert one.t_step == pytest.approx(sum(one.stages.values()) / 2)
    assert one.bottleneck == "version chain"


def test_full_overlap_is_the_max_of_stages():
    """Setting k at or above full overlap changes nothing, so leaving it unset is the max of the stages."""
    for kb, kr in [(1, 1), (2, 1), (1, 3), (3, 2)]:
        cfg = with_cfg(BASE, k_broadcast=kb, k_rollout=kr)
        free, bound = (simulate(with_cfg(cfg, staleness=k).build(*CEIL)) for k in (None, 2 * kb + kr - 1))
        assert free.t_step == bound.t_step == max(free.stages.values())


def test_per_step_flop_unchanged():
    """Pipelining changes when a batch finishes, not what it computes."""
    assert per_step_flop(with_cfg(BASE, k_rollout=8)) == pytest.approx(per_step_flop(BASE), rel=1e-12)


def test_spare_concurrency_pipelines_almost_freely():
    """4x the inference nodes of the ceiling leaves ~4 sequences per node: four batches fit in one wave,
    so a batch completes ~4x as often (less the larger KV reads)."""
    n_train, n_inf = CEIL[0], CEIL[1] * 4
    one, four = _roll({}, n_train, n_inf), _roll({"k_rollout": 4}, n_train, n_inf)
    assert four.n_waves == one.n_waves == 1
    assert four.seqs_per_wave == pytest.approx(4 * one.seqs_per_wave)
    assert 3.0 < one.t_rollout / four.t_rollout < 4.0


def test_saturated_pool_gains_nothing():
    """With far more sequences than slots, pipelining only reorders the same waves."""
    n_train, n_inf = CEIL[0], 64 * 16
    one, four = _roll({}, n_train, n_inf), _roll({"k_rollout": 4}, n_train, n_inf)
    assert four.n_waves > 1
    assert four.t_rollout == pytest.approx(one.t_rollout, rel=0.02)


def test_broadcast_unaffected_by_rollout_depth():
    sim = lambda **kw: simulate(with_cfg(BASE, **kw).build(*CEIL))
    assert sim(k_rollout=4).t_bc == sim().t_bc
    assert sim(k_broadcast=4).t_bc == pytest.approx(sim().t_bc / 4)


def test_best_lag_split_beats_either_pure_lever():
    """At the 1M-GPU ceiling decode latency and the broadcast tie, so a lag budget of 3 is worth more
    split between them than spent on one."""
    cfg = with_cfg(BASE, stock_gpus=1_000_000)
    best = best_lag_split(cfg, 3)
    pure = {(kr, kb): max_compute_operating_point(with_cfg(cfg, k_rollout=kr, k_broadcast=kb, staleness=3))["t_step"]
            for kr, kb in [(1, 3), (3, 1)]}
    assert best["result"]["t_step"] <= min(pure.values())
    assert best["result"]["t_step"] < max_compute_operating_point(cfg)["t_step"]


def test_charts_use_the_best_split():
    """The headline has no slack, so it keeps one batch and one broadcast per step; a slow link broadcasts every
    second step and a fast one generates two batches at once. Neither metric does worse than the default split."""
    split = lambda **kw: (lambda b: (b["k_rollout"], b["k_broadcast"]))(best_split(with_cfg(BASE, **kw)))
    assert split() == (1, 1)
    assert split(compression=4.0) == (1, 2)
    assert split(compression=64.0) == (2, 1)
    for kw in ({}, {"compression": 4.0}, {"inf_bw_mult": 0.5}):
        cfg = with_cfg(BASE, target_c_rl=2.5e26, **kw)
        row, ev = min_gpus(cfg, 180), evaluate(cfg, 180 * 86400)
        assert (row["status"] == "ok") >= ev["feasible"]
        assert row["gpus"] <= ev["gpus"] if ev["feasible"] else row.get("fastest_d", row["wall_d"]) <= ev["fastest_d"] * (1 + 1e-4)


def test_explicit_splits_are_kept():
    for kw in ({"k_broadcast": 0}, {"k_broadcast": 2}, {"k_rollout": 3}):
        cfg = with_cfg(BASE, **kw)
        row = max_compute(cfg, cfg.stock_gpus, 180)
        assert (row["k_broadcast"], row["k_rollout"]) == (cfg.k_broadcast, cfg.k_rollout)
        assert row["t_step"] == max_compute_operating_point(cfg)["t_step"]
