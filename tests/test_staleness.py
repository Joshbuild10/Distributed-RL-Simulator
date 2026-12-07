"""Off-policy staleness: the broadcast interval (k_broadcast) and rollout pipelining (k_rollout) share one
max-lag budget, k_broadcast + k_rollout - 1."""
import pytest

from feasibility import FeasConfig, best_lag_split, lag_splits, max_compute_operating_point, per_step_flop, with_cfg
from model import simulate
from specs import AlgoSpec

BASE = FeasConfig(target_c_rl=2.5e25)
# The default config's 1M-GPU ceiling allocation: 244 trainer nodes (128 GPUs), 6,443 inference nodes (16 GPUs).
# One wave of ~15 sequences per node against a concurrency cap of 22.
CEIL = (244 * 128, 6443 * 16)


def _roll(cfg, n_train, n_inf):
    return simulate(with_cfg(BASE, **cfg).build(n_train, n_inf)).ro


def test_max_lag():
    assert AlgoSpec().max_lag == 1
    assert AlgoSpec(k_broadcast=4).max_lag == 4
    assert AlgoSpec(k_rollout=4).max_lag == 4
    assert AlgoSpec(k_broadcast=3, k_rollout=2).max_lag == 4
    assert AlgoSpec(k_broadcast=0).max_lag == 0


def test_invalid_combinations():
    with pytest.raises(ValueError):
        AlgoSpec(k_broadcast=0, k_rollout=2)      # on-policy cannot pipeline
    with pytest.raises(ValueError):
        AlgoSpec(k_rollout=0.5)
    with pytest.raises(ValueError):
        lag_splits(0)


def test_lag_splits():
    assert lag_splits(1) == [(1, 1)]
    assert lag_splits(4) == [(1, 4), (2, 3), (3, 2), (4, 1)]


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
    pure = {(kr, kb): max_compute_operating_point(with_cfg(cfg, k_rollout=kr, k_broadcast=kb))["t_step"]
            for kr, kb in [(1, 3), (3, 1)]}
    assert len(best["tried"]) == 3
    assert best["result"]["t_step"] <= min(pure.values())
    assert best["result"]["t_step"] < max_compute_operating_point(cfg)["t_step"]
