"""
solver.py -- Sizing and evaluation: the smallest cluster that finishes a run in a window, the fastest
run on a fixed fleet, the maximum compute a stock can spend, and the WAN link a run needs.
"""
import functools
import heapq
import math

import penalties as pen
from model import simulate
from .config import with_cfg
from .hardware import GPU_STEP, effective_node_gpus

# ---------------------------------------------------------------------------
# Core quantities
# ---------------------------------------------------------------------------
def per_step_flop(cfg):
    """Total FLOP per RL step (train + rollout); node-independent, so cheap to probe once."""
    r = simulate(cfg.build(64, 512))
    return r.tc.c_update + r.ro.c_rollout_total


def n_steps(cfg):
    return cfg.target_c_rl / per_step_flop(cfg)


def gpus_of(r):
    """Total GPUs allocated in a simulate result (asymmetric train/inference node sizes)."""
    s = r.scenario
    return s.train_hw.n_nodes * s.train_hw.gpus_per_node + s.inf_hw.n_nodes * s.inf_hw.gpus_per_node


def total_time(cfg, n_train_gpus, n_inf_gpus, tp=1):
    """Wall-clock to finish; inf if the config can't run:
      - inference weights don't fit a serving group (ro.model_fits) -> simulate() NaNs;
      - a replica + resident activation doesn't fit ONE trainer node (mem.fits) -> would need cross-node
        model parallelism, which this model disallows, so the config is inadmissible."""
    try:
        r = simulate(cfg.build(n_train_gpus, n_inf_gpus, tp))
    except (ValueError, ZeroDivisionError, OverflowError):
        return float("inf"), None
    if (r is None or not math.isfinite(r.t_step) or r.t_step <= 0
            or not r.ro.model_fits or not r.mem.fits):
        return float("inf"), r
    return n_steps(cfg) * r.t_step / r.goodput, r


# ---------------------------------------------------------------------------
# Allocation search
# ---------------------------------------------------------------------------
# An allocation is a trainer size and an inference size. Both questions are one search over trainer sizes:
#   min_gpus_for_tsb(tsb)   inference gets the fewest GPUs that keep the step within tsb -> smallest total
#   optimal_split(budget)   inference gets the rest of the budget                        -> shortest step
# A bigger trainer never slows the update and a bigger pool never slows the rollouts. So nothing in a range of
# trainer sizes can beat the update at its large end combined with the inference its small end allows. _search drops
# every range whose bound can't win, so it tries few sizes and still returns the optimum. Gradient sync is the
# exception for trainers: it starts at the second node, so one node and several are separate ranges, and it ends
# the gain from more nodes, so _Stages.trainers stops there.
# Rahman's inference tails also grow with the pool. With them on, the allocation is valid but not guaranteed optimal.
# TSB_TOL: step times this close (relative) count as equal.
TSB_TOL = 1e-6
# NEAR_FASTEST: a run that misses its window is sized to finish within this fraction of the fastest possible time.
# The last 1% of speed can take most of the stock, which no one would buy.
NEAR_FASTEST = 0.01


class _Sizes:
    """The pool sizes build() can allocate, smallest first: multiples of GPU_STEP inside one node, then whole
    nodes (whole groups of tp nodes once tp > 1)."""

    def __init__(self, node, tp=1):
        self.unit = node * tp
        self.part = range(GPU_STEP, node, GPU_STEP) if tp == 1 else range(0)
        self.first = -(-GPU_STEP // self.unit)             # nodes smaller than GPU_STEP start at several
        self.one = len(self.part) if self.first == 1 else -1                # index of one full node

    def __getitem__(self, i):
        n = len(self.part)
        return self.part[i] if i < n else self.unit * (i - n + self.first)

    def upto(self, gpus):
        """Index of the largest size within gpus, or -1."""
        n = len(self.part)
        i = min(gpus // GPU_STEP, n) - 1 if gpus < self.unit else n + gpus // self.unit - self.first
        return max(-1, int(i))


@functools.lru_cache(maxsize=256)
def _stage_memo(_key):
    return {}


class _Stages:
    """Stage times of cfg by pool size, each simulated once. They don't depend on the RL budget, the stock or
    (k_rollout aside) how the staleness is spent, so every solve of one workload and hardware shares them."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.memo = _stage_memo(repr(with_cfg(cfg, target_c_rl=1.0, stock_gpus=1, k_rollout=1, k_broadcast=1,
                                              staleness=None)))

    def _run(self, n_train, n_inf, tp=1):
        c, inf = self.cfg, float("inf")
        try:
            r = simulate(c.build(n_train, n_inf, tp))
            update = r.t_update if r.mem.fits else inf
            infer = (r.ro.t_rollout if r.ro.model_fits and math.isfinite(r.ro.t_rollout) else inf,
                     r.t_verify, r.t_bc * max(c.k_broadcast, 1))
        except (ValueError, ZeroDivisionError, OverflowError):
            update, infer = inf, (inf, 0.0, 0.0)
        self.memo[n_train], self.memo[c.k_rollout, tp, n_inf] = update, infer

    def update(self, n_train):
        """Update time; inf if a replica doesn't fit one trainer node."""
        if n_train not in self.memo:
            self._run(n_train, self.cfg.gpus_per_node)
        return self.memo[n_train]

    def trainers(self, sizes, gpus):
        """Index of the largest trainer within gpus worth using: past the fastest update, more nodes only cost GPUs."""
        lo, hi = min(sizes.one, sizes.upto(gpus)), sizes.upto(gpus)
        if hi > lo:
            lo += 1                                        # the smallest trainer that syncs
            while lo < hi:
                mid = (lo + hi) // 2
                lo, hi = (mid + 1, hi) if self.update(sizes[mid + 1]) < self.update(sizes[mid]) else (lo, mid)
        return hi

    def inference(self, n_inf, tp):
        """(rollout, verification, one full weight transfer); an inf rollout if the weights don't fit."""
        key = (self.cfg.k_rollout, tp, n_inf)
        if key not in self.memo:
            self._run(self.cfg.train_gpus_per_node, n_inf, tp)
        return self.memo[key]

    def step(self, update, inference):
        """The step these stages make: model.simulate's composition."""
        roll, verify, send = inference
        k_b, k_r, lag = self.cfg.k_broadcast, self.cfg.k_rollout, self.cfg.staleness
        if k_b < 1:
            return send + roll + verify + update
        if lag is None:
            lag = 2 * k_b + k_r - 1
        return max(roll + verify, update, send / k_b, (send + roll * k_r + verify + update) / (lag + 2 - k_b))


def _search(sizes, last, value, bound, beat, tol=0.0):
    """The trainer size i in 0..last with the lowest value(i), or None if none is below `beat`. Nothing in lo..hi
    may be lower than bound(lo, hi). Ranges are halved, most promising first, until no bound beats the best by tol."""
    best, at, tried = beat, None, set()
    heap = [(bound(lo, hi), lo, hi) for lo, hi in ((0, min(sizes.one, last)), (sizes.one + 1, last)) if lo <= hi]
    heapq.heapify(heap)
    while heap:
        floor, lo, hi = heapq.heappop(heap)
        if floor >= best * (1 - tol):
            break
        mid = min(max(sizes.upto(math.sqrt(sizes[lo] * sizes[hi])), lo + 1), hi - 1) if hi - lo > 1 else lo
        for i in (lo, hi, mid):
            if i not in tried:
                tried.add(i)
                v = value(i)
                if v < best:
                    best, at = v, i
        if hi - lo > 1:
            for a, z in ((lo, mid), (mid, hi)):
                floor = bound(a, z)
                if floor < best * (1 - tol):
                    heapq.heappush(heap, (floor, a, z))
    return at


def _pack(tt, r):
    return (tt, r.scenario.train_hw.n_nodes, r.scenario.inf_hw.n_nodes, r,
            (gpus_of(r) - r.scenario.inf_hw.n_nodes * r.scenario.inf_hw.gpus_per_node) / gpus_of(r))


def _tp_candidates(cfg):
    """Serving-group sizes the solver may use, smallest first: powers of two up to inf_tp_max."""
    cap, out, t = max(1, cfg.inf_tp_max), [], 1
    while t <= cap:
        out.append(t); t *= 2
    if out[-1] != cap:
        out.append(cap)
    return out


def min_gpus_for_tsb(cfg, tsb, budget=None, beat=math.inf):
    """Fewest GPUs whose step fits the per-step time budget tsb, over every trainer size and serving-group size.
    -> dict(n_train, n_inf, tp, gpus, tt, r), or None if tsb is out of reach inside `budget` (default
    cfg.stock_gpus) or needs `beat` GPUs or more."""
    if not (tsb > 0 and math.isfinite(tsb)):
        return None
    stock = cfg.stock_gpus if budget is None else budget
    limit = tsb * (1 + 1e-9)
    st, train, found = _Stages(cfg), _Sizes(cfg.train_gpus_per_node), None
    for tp in _tp_candidates(cfg):
        pool, need = _Sizes(cfg.gpus_per_node, tp), {}
        last, top = st.trainers(train, stock - pool[0]), pool.upto(stock - train[0])
        if last < 0:
            continue

        def inference_for(i):
            """Fewest inference GPUs that make tsb beside trainer size i; inf if the stock can't."""
            if i not in need:
                update = st.update(train[i])
                fits = lambda j: st.step(update, st.inference(pool[j], tp)) <= limit
                lo, hi = -1, 0                             # lo misses tsb; double hi until it doesn't, then bisect
                while update <= limit and hi < top and not fits(hi):
                    lo, hi = hi, min(2 * hi + 1, top)
                if update > limit or not fits(hi):
                    need[i] = math.inf
                else:
                    while hi - lo > 1:
                        mid = (lo + hi) // 2
                        lo, hi = (lo, mid) if fits(mid) else (mid, hi)
                    need[i] = pool[hi]
            return need[i]

        def total(i, j):
            """Trainer size i beside the inference that trainer size j needs."""
            gpus = train[i] + inference_for(j)
            return gpus if gpus <= stock else math.inf

        i = _search(train, last, lambda i: total(i, i), total, beat)
        if i is not None:
            beat, found = total(i, i), (train[i], inference_for(i), tp)
    if found is None:
        return None
    tt, r = total_time(cfg, *found)
    if r is None or not math.isfinite(tt) or gpus_of(r) > stock or r.t_step > limit:
        return None
    return dict(n_train=found[0], n_inf=found[1], tp=found[2], gpus=gpus_of(r), tt=tt, r=r)


def optimal_split(cfg, total_gpus, beat=math.inf):
    """Shortest step on total_gpus, built from the fewest GPUs that reach it (to TSB_TOL).
    -> (time, n_train_nodes, n_inf_nodes, r, train_frac), time inf if nothing fits or beats a `beat`-second step."""
    steps, best, found = n_steps(cfg), beat, None
    if math.isfinite(steps) and steps > 0:
        st, train = _Stages(cfg), _Sizes(cfg.train_gpus_per_node)
        for tp in _tp_candidates(cfg):
            pool = _Sizes(cfg.gpus_per_node, tp)
            last = st.trainers(train, total_gpus - pool[0])
            if last < 0:
                continue

            def rest(i):
                """Inference GPUs that trainer size i leaves."""
                return pool[pool.upto(total_gpus - train[i])]

            def step(i, j):
                """Step with trainer size i and the inference that trainer size j leaves."""
                return st.step(st.update(train[i]), st.inference(rest(j), tp))

            i = _search(train, last, lambda i: step(i, i), lambda lo, hi: step(hi, lo), best, TSB_TOL)
            if i is not None:
                best, found = step(i, i), (train[i], rest(i), tp)
    if found is None:
        return float("inf"), 1, 1, None, 0.0
    tt, r = total_time(cfg, *found)
    sol = min_gpus_for_tsb(cfg, best * (1 + TSB_TOL), total_gpus)
    while sol:
        tt, r = sol["tt"], sol["r"]
        # With penalties a smaller pool has shorter tails, so it can be faster still.
        sol = min_gpus_for_tsb(cfg, r.t_step * (1 - 1e-3), total_gpus) if cfg.penalty.enabled else None
    return _pack(tt, r)


def min_cluster(cfg, target_s, beat=math.inf):
    """Smallest total GPU count finishing within target_s, capped by the stock -- i.e. the minimum
    hardware whose every stage fits the window's per-step budget. Returns dict or None (infeasible
    even at the full stock, or not below `beat` GPUs)."""
    steps = n_steps(cfg)
    if not (math.isfinite(steps) and steps > 0):
        return None
    # Goodput stretches the wall-clock, so the per-step budget is window * u / N_steps. u depends a
    # little on the allocation (failure rate scales with GPUs), so re-solve until the run fits.
    tsb = target_s / steps
    for _ in range(4):
        sol = min_gpus_for_tsb(cfg, tsb, beat=beat)
        if sol is None or sol["tt"] <= target_s * (1 + 1e-9):
            break
        tsb *= target_s / sol["tt"]
    if sol is None or sol["tt"] > target_s * (1 + 1e-9):
        return None
    r, g = sol["r"], sol["gpus"]
    return dict(gpus=g, nt=r.scenario.train_hw.n_nodes, ni=r.scenario.inf_hw.n_nodes,
                tt=sol["tt"], r=r,
                frac=(g - r.scenario.inf_hw.n_nodes * r.scenario.inf_hw.gpus_per_node) / g)


def min_wall_full_stock(cfg):
    """Fastest achievable wall-clock: throw the whole stock at it (optimal split).
    Below the window -> a stock/window limit; above -> the latency wall."""
    tt, nt, ni, r, f = optimal_split(cfg, cfg.stock_gpus)
    return dict(gpus=gpus_of(r) if r else cfg.stock_gpus, nt=nt, ni=ni, tt=tt, r=r, frac=f)


def evaluate(cfg, window_s, beat=None, near=NEAR_FASTEST):
    """THE unifier. One operating point per (cfg, window), ALWAYS populated:
        feasible in window -> the MIN cluster that hits it;
        infeasible         -> the MIN cluster within `near` of the fastest wall-clock the stock can reach
                              (near=0: the fastest run itself). fastest_s / fastest_d hold that wall-clock;
        weights don't fit  -> runnable=False (no single-node inference; genuinely unrepresentable).
    So downstream tables never drop the wall-clock/split just because the window is missed.
    With `beat` (GPUs that already make the window) only a smaller cluster counts: anything else is None."""
    sol = min_cluster(cfg, window_s, math.inf if beat is None else beat)
    feasible, fastest = sol is not None, None
    if not feasible:
        if beat is not None:
            return None
        sol = min_wall_full_stock(cfg)
        fastest = sol["tt"]
        if near and math.isfinite(fastest):
            sol = min_cluster(cfg, fastest * (1 + near), beat=sol["gpus"]) or sol
    gpus = sol["gpus"]
    tt, r = sol["tt"], sol["r"]
    runnable = math.isfinite(tt) and r is not None
    cost = gpus * tt / 3600 * cfg.gpu_hr_usd if runnable else float("inf")
    return dict(
        feasible=feasible, runnable=runnable, window_s=window_s,
        gpus=gpus, N=sol["nt"] + sol["ni"], nt=sol["nt"], ni=sol["ni"], frac=sol["frac"],
        wall_s=tt, wall_d=(tt / 86400 if runnable else float("inf")),
        fastest_s=fastest, fastest_d=(None if fastest is None else fastest / 86400),   # None if feasible
        cost=cost, bottleneck=(r.bottleneck if r else "no-fit"),
        pct_stock=100 * gpus / cfg.stock_gpus, r=r,
        # Quality factor (penalties.py): what the compute is worth vs a co-located run. Reported
        # alongside, never used to size -- quality-adjusted compute is a separate presentation.
        eta=(r.eta if r else 1.0), goodput=(r.goodput if r else 1.0),
        # Training steps to spend cfg.target_c_rl at this RL config -- a property of the batch
        # size/model/target, NOT of the cluster or window (per_step_flop is node-count-independent).
        steps=n_steps(cfg) if runnable else float("nan"),
    )


# Link speed at which the weight broadcast is definitely NOT a step bottleneck (~1 Pbit/s -- for any
# model here t_bc collapses to the fixed latency floor). required_bcast_mbps solves the operating
# point AT this speed so the metric is decoupled from the config's own link and compression.
BCAST_FREE_MBPS = 1e9


def required_bcast_mbps(cfg, window_s):
    """Minimum weight-sync link x compression (Mbps at 1x) for the broadcast to stay hidden -- not
    become the step-time bottleneck -- at this target/window. -> (mbps_or_None, ev).

    Solved with the broadcast effectively FREE (BCAST_FREE_MBPS), so evaluate() picks the allocation
    and its stage times without the current link or compression influencing them. Otherwise the
    metric is circular: a slow link slackens the trainer and would report a LOWER requirement, and
    the same coupling made it drift with the compression knob.

    The broadcast overlaps the whole step (>=1-step off-policy: concurrent with the next step's
    generation AND update), so under t_step = max(gen, update, bcast) it is hidden iff it fits under
    the SLOWER compute stage, max(rollout+verify, update). k_broadcast >= 2 gives it k_broadcast steps.

    Returned at 1x and compression-independent -- uncompressed volume over the time budget -- so a
    real compression factor simply divides it. None when the model doesn't fit, or when even a free
    link's latency floor exceeds the budget: no finite bandwidth suffices, which is a real answer."""
    ev = evaluate(with_cfg(cfg, wan_mbps=BCAST_FREE_MBPS), window_s, near=0)
    if not ev["runnable"]:
        return None, ev
    r = ev["r"]
    t_compute = max(r.t_update, r.stages["rollout+verify"])   # broadcast hides behind the slower stage
    lat = r.scenario.net.latency
    k = max(r.scenario.algo.k_broadcast, 1)                   # >= 2 amortises the broadcast over k steps
    # Penalties put a fan-out tail f on (volume / bw + latency); hidden iff f*(V/bw + lat) <= k*t_compute.
    p = r.scenario.penalty
    f = pen.straggler_factor(r.scenario.inf_hw.n_nodes, p.inf_mode) if p.enabled else 1.0
    budget = k * t_compute / f - lat
    if not (math.isfinite(t_compute) and budget > 0):
        return None, ev
    raw_weight_bytes = cfg.b_weights_inf * cfg.model.p_total  # uncompressed broadcast volume (1x)
    need = raw_weight_bytes * 8 / 1e6 / budget
    # A distributed trainer also all-reduces gradients every step (up + down, no k amortisation) over
    # the same link; the requirement is whichever transfer needs more.
    hw = r.scenario.train_hw
    n_rep = hw.n_nodes // max(1, math.ceil(hw.n_shard / hw.gpus_per_node))
    if cfg.train_distributed and n_rep > 1:
        fs = pen.straggler_factor(n_rep, p.mode) if p.enabled else 1.0
        sync_budget = t_compute / fs - lat
        if sync_budget <= 0:
            return None, ev
        # Its own compression, so convert to the broadcast's 1x basis: the link x broadcast compression
        need = max(need, 2 * r.scenario.algo.b_grads * cfg.model.p_total * cfg.compression
                   / cfg.grad_compression * 8 / 1e6 / sync_budget)
    return need, ev


def max_compute_operating_point(cfg, stock=None, beat=math.inf):
    """The window-INDEPENDENT max-throughput operating point: split, T_step (+ the per-stage
    breakdown), achieved whole-cluster MFU, bottleneck, per-step FLOP. `stock` overrides
    cfg.stock_gpus. None if the model doesn't fit, or no step is shorter than `beat`. Computed once per (cfg, stock) so a caller
    sweeping windows never re-runs optimal_split.

    The MFU here is derived, not echoed: r.mfu_model/r.mfu_hw only see the trainer's own t_update,
    so they are identical at every stock size. This divides actual FLOPs (train + rollout) by
    T_step x the combined peak of every allocated GPU, so a pool idling on the other stage's
    bottleneck drags it down -- it moves with the split (and craters when broadcast dominates)."""
    c = cfg if stock is None else with_cfg(cfg, stock_gpus=stock)
    eff = effective_node_gpus(c.gpus_per_node, c.stock_gpus)
    if eff != c.gpus_per_node:
        c = with_cfg(c, gpus_per_node=eff)
    sol = optimal_split(c, c.stock_gpus, beat)   # total_time ~monotone in GPUs: whole stock, split optimally
    if sol is None or not math.isfinite(sol[0]) or sol[3] is None:
        return None
    tt, nt, ni, r, frac = sol
    # Per-step time is r.t_step; optimal_split's `tt` is the whole-run wall-clock (n_steps x t_step).
    pf = per_step_flop(c)   # node-count-independent == r.tc.c_update + r.ro.c_rollout_total
    s = r.scenario
    total_peak = s.train_hw.n_nodes * s.train_hw.flops + s.inf_hw.n_nodes * s.inf_hw.flops
    # model-FLOPs convention: strip the recompute coefficient off the training term only (inference
    # is forward-only) -- mirrors model.py's own model_flops.
    model_flops_step = (3.0 / (3 + s.algo.recomp_act + s.algo.recomp_old)) * r.tc.c_update + r.ro.c_rollout_total
    return dict(gpus=gpus_of(r), n_total=nt + ni, nt=nt, ni=ni, frac=frac,
                t_step=r.t_step, t_update=r.t_update, t_rollout=r.stages["rollout+verify"],
                t_broadcast=r.t_bc, bottleneck=r.bottleneck,
                mfu_model=model_flops_step / (r.t_step * total_peak),
                mfu_hw=pf / (r.t_step * total_peak),
                per_step_flop=pf, goodput=r.goodput, eta=r.eta)


def steps_and_c_rl(op, window_s):
    """Window-dependent numbers from an operating point: (steps, max achievable C_RL). Pure
    arithmetic, so sweeping many windows over one op is free. Goodput removes failure downtime;
    multiply by op["eta"] separately for quality-adjusted compute."""
    steps = window_s * op.get("goodput", 1.0) / op["t_step"]
    return steps, op["per_step_flop"] * steps


# ---------------------------------------------------------------------------
# Staleness budget
# ---------------------------------------------------------------------------
# Papers bound the MAXIMUM lag of a trained token (AReaL's eta, prime-rl's max_staleness), counted from the
# policy version its response started on. Delivering the weights, a broadcast interval k_broadcast and a rollout
# pipeline k_rollout deep all spend that budget: every stage overlaps at k = 2 k_broadcast + k_rollout - 1.
# best_lag_split spends it where it buys the most.
def lag_splits(max_lag):
    """Every (k_rollout, k_broadcast) worth trying at staleness max_lag (an integer >= 1): from full overlap
    (k = 2 k_broadcast + k_rollout - 1) up to the most batches the version chain allows (k + 2 - k_broadcast).
    k_broadcast stops at k / 2 + 1: past that, the chain loses at least what the broadcast gains."""
    k = int(max_lag)
    if k < 1 or k != max_lag:
        raise ValueError(f"max_lag must be an integer >= 1, got {max_lag}")
    return [(kr, kb) for kb in range(1, k // 2 + 2) for kr in range(max(1, k + 1 - 2 * kb), k + 3 - kb)]


def best_lag_split(cfg, max_lag, solve=max_compute_operating_point, score=lambda op: op["t_step"]):
    """Try every split of a max-lag budget and keep the best. solve(cfg) -> result or None (unrunnable);
    score(result) -> lower is better. Default: the max-compute operating point at cfg.stock_gpus, scored by
    step time (per-step FLOP does not depend on the split, so the shortest step spends the most compute).
    A later split must win by more than the solver's tolerance, so ties keep the simplest one.
    -> dict(k_rollout, k_broadcast, result, tried=[(k_rollout, k_broadcast, score or None), ...]), or None."""
    best, tried = None, []
    for kr, kb in lag_splits(max_lag):
        c = with_cfg(cfg, k_rollout=kr, k_broadcast=kb, staleness=max_lag)
        if solve is max_compute_operating_point:
            res = solve(c, beat=best[2] * (1 - TSB_TOL) if best else math.inf)
        else:
            res = solve(c)
        sc = score(res) if res is not None else None
        tried.append((kr, kb, sc))
        if sc is not None and math.isfinite(sc) and (best is None or sc < best[2] * (1 - TSB_TOL)):
            best = (kr, kb, sc, res)
    if best is None:
        return None
    return dict(k_rollout=best[0], k_broadcast=best[1], result=best[3], tried=tried)


def best_lag_evaluate(cfg, max_lag, window_s, near=NEAR_FASTEST):
    """evaluate at the best split of the staleness budget: the fewest GPUs that make the window or, if no split can,
    the fewest within `near` of the fastest wall-clock of any split."""
    def fewest(window):
        """The split that makes `window` with the fewest GPUs, else the split with the fastest wall-clock."""
        gpus = None

        def solve(c):
            nonlocal gpus
            ev = evaluate(c, window, beat=gpus, near=0)
            if ev is not None and ev["feasible"]:
                gpus = ev["gpus"]
            return ev
        return best_lag_split(cfg, max_lag, solve,
                              lambda ev: ev["gpus"] if ev["feasible"] else cfg.stock_gpus + ev["wall_s"])

    best = fewest(window_s)
    if best is None or best["result"]["feasible"] or not (near and best["result"]["runnable"]):
        return best
    fastest = best["result"]
    close = fewest(fastest["wall_s"] * (1 + near))
    if not close["result"]["feasible"] or close["result"]["gpus"] >= fastest["gpus"]:
        return best
    close["result"].update(feasible=False, window_s=window_s, fastest_s=fastest["wall_s"], fastest_d=fastest["wall_d"])
    return close
