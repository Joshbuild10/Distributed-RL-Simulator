"""
Section 2.1 -- decentralised vs a centralised datacentre: what the WAN, the node size and the trainer's
placement cost, holding everything else at the threat model.
"""
from feasibility import MODELS, per_step_flop, with_cfg
from model import simulate
from ..scenarios import TARGETS, scenario
from ..spec import Fig, register, stock_label
from ..sweep import max_compute, max_compute_lag, min_gpus, sweep
from ..spec import fmt_count
from .feasibility import days, target_label, target_refs

STOCKS = (128, 1_024, 10_000, 100_000, 1_000_000)     # 64 GPUs cannot form two NVL72 nodes
NODE_SIZES = (16, 32, 64, 72, 128)
NODE_STOCK = 1_500_000
SETUPS = ("decentralised", "centralised")


def _node_label(n):
    return f"{n}\n(NVL72)" if n == 72 else str(n)


def _setups_min(fig_id, title, opts, extra=(), caption=""):
    data = sweep({"target": list(TARGETS), "setup": list(SETUPS)},
                 lambda p: min_gpus(scenario(opts, p["setup"], *extra, target=p["target"]), 180))
    return Fig(fig_id, title, "bars", data, x="target", series="setup", ylabel="GPUs to finish in 180 days",
               x_fmt=target_label, series_fmt=str.capitalize, caption=caption)


def _setups_max(fig_id, title, opts, extra=(), caption=""):
    data = sweep({"stock": list(STOCKS), "setup": list(SETUPS)},
                 lambda p: max_compute(scenario(opts, p["setup"], *extra), p["stock"], 180))
    return Fig(fig_id, title, "bars", data, x="stock", series="setup", ylabel="RL compute (FLOP)",
               xlabel="GPU stock", fmt="sci", refs=target_refs(), x_fmt=stock_label, series_fmt=str.capitalize,
               caption=caption)


CEN_NOTE = ("Centralised: 72-GPU NVL72 nodes, 1 Tbps fabric, up to 4-node tensor parallelism. "
            "Decentralised: 16-GPU islands on 1 Gbps.")


@register("dec_vs_cen_min", "2.1")
def dec_vs_cen_min(opts):
    return _setups_min("2n", "Decentralised vs centralised: minimum GPUs to finish (180 days)", opts,
                       caption=CEN_NOTE)


@register("dec_vs_cen_max", "2.1")
def dec_vs_cen_max(opts):
    return _setups_max("2o", "Decentralised vs centralised: maximum RL compute in 180 days", opts,
                       caption=CEN_NOTE + " The decentralised ceiling is a per-step latency wall, not the WAN alone: "
                       "one decode wave on a 16-GPU island takes about as long as the 1 Gbps broadcast, "
                       "so compressing the weights further lifts it only slightly.")


@register("dec_vs_cen_min_4x", "2.1")
def dec_vs_cen_min_4x(opts):
    return _setups_min("2p", "Same at 4x broadcast compression: minimum GPUs", opts, extra=("broadcast_4x",),
                       caption="A 4x larger broadcast brings the WAN wall to far smaller budgets.")


@register("dec_vs_cen_max_4x", "2.1")
def dec_vs_cen_max_4x(opts):
    return _setups_max("2q", "Same at 4x broadcast compression: maximum RL compute", opts, extra=("broadcast_4x",),
                       caption="Decentralised compute plateaus lower; the terabit fabric keeps scaling.")


@register("node_size_max", "2.1")
def node_size_max(opts):
    data = sweep({"node": list(NODE_SIZES), "window_d": [180]},
                 lambda p: max_compute(scenario(opts, "centralised_fabric", gpus_per_node=p["node"]), NODE_STOCK, 180))
    return Fig("2r", f"Inference node size vs maximum RL compute ({stock_label(NODE_STOCK)}-GPU stock, 180 days)",
               "bars", data, x="node", series="window_d", ordinal=True, ylabel="RL compute (FLOP)",
               xlabel="GPUs per NVLink domain", fmt="sci", refs=target_refs(), x_fmt=_node_label, series_fmt=days,
               caption="Link held at the centralised fabric to isolate node size: a bigger domain streams the "
                       "weights faster per sequence, so compute rises monotonically.")


@register("node_size_min", "2.1")
def node_size_min(opts):
    data = sweep({"target": list(TARGETS), "node": list(NODE_SIZES)},
                 lambda p: min_gpus(scenario(opts, "centralised_fabric", target=p["target"],
                                             gpus_per_node=p["node"]), 180))
    return Fig("2s", "Inference node size vs minimum GPUs, per RL budget (180 days)", "bars", data, x="target",
               series="node", ordinal=False, ylabel="GPUs to finish in 180 days", x_fmt=target_label,
               series_fmt=lambda n: f"{n}/node" + (" (NVL72)" if n == 72 else ""),
               caption="Node size barely matters below ~1e24 FLOP and dominates at frontier scale.")


def _trainer(fig_id, opts, model):
    setups = {"Co-located trainer": ("colocated_trainer",), "Distributed, 150x gradients": ("grad_150x",),
              "Distributed, 16x gradients": ("grad_16x",)}
    data = sweep({"stock": list(STOCKS), "trainer": list(setups)},
                 lambda p: max_compute(scenario(opts, "decentralised", *setups[p["trainer"]], model=MODELS[model]),
                                       p["stock"], 180))
    m = MODELS[model]
    sync = {c: 2 * 2 * m.p_total / c / 125e6 + 0.5 for c in (150, 16)}
    return Fig(fig_id, f"Trainer placement: maximum RL compute in 180 days ({m.name})", "bars", data, x="stock",
               series="trainer", ylabel="RL compute (FLOP)", xlabel="GPU stock", fmt="sci", refs=target_refs(),
               x_fmt=stock_label,
               caption=f"Distributed trainers all-reduce gradients every step over the 1 Gbps WAN: "
                       f"{sync[150]:.0f} s at 150x, {sync[16]:.0f} s at 16x.")


@register("trainer_dense", "2.1")
def trainer_dense(opts):
    return _trainer("2t", opts, "Llama3-405B")


@register("trainer_moe", "2.1")
def trainer_moe(opts):
    return _trainer("2u", opts, "Qwen3-235B-A22B")


# --- The walls as a roofline ---------------------------------------------------------------------
ROOF_NODES = (16, 32, 128)                            # scale-up domains: the cap, 2x, a full hidden site
ROOF_COMPRESSIONS = (4, 8, 16, 32, 64, 128, 256)
WINDOW_D = 180


def _walls(cfg, compressions, window_d):
    """The stage floors that more GPUs cannot lower, as compute in the window: the weight broadcast at
    each compression (rises with it), and the trainer's gradient all-reduce (flat). Both from the
    simulator's own stage times, GPU-independent."""
    budget = window_d * 86400 * per_step_flop(cfg)
    def bc(c):
        cc = with_cfg(cfg, compression=c)
        return simulate(cc.build(cc.train_gpus_per_node, cc.gpus_per_node)).t_bc
    bcast = tuple((c, budget / bc(c)) for c in compressions)
    guides = [("Broadcast wall (1 Gbps)", bcast)]
    t_sync = simulate(cfg.build(2 * cfg.train_gpus_per_node, cfg.gpus_per_node)).t_sync
    if t_sync and t_sync > 0:
        y = budget / t_sync
        guides.append((f"Gradient all-reduce wall ({cfg.grad_compression:g}x)",
                       ((compressions[0], y), (compressions[-1], y))))
    return tuple(guides)


@register("walls_roofline", "2.1")
def walls_roofline(opts):
    base = scenario(opts, "decentralised")
    data = sweep({"compression": list(ROOF_COMPRESSIONS), "node": list(ROOF_NODES)},
                 lambda p: max_compute(scenario(opts, "decentralised", gpus_per_node=p["node"],
                                                compression=p["compression"]), NODE_STOCK, WINDOW_D))
    here = data[(data["node"] == base.gpus_per_node) & (data["compression"] == base.compression)]
    marks = (() if here.empty or not here["value"].notna().iloc[0] else
             (("threat model", float(base.compression), float(here["value"].iloc[0])),))
    return Fig("2v", f"The two walls: maximum RL compute by broadcast compression and inference node size "
                     f"({stock_label(NODE_STOCK)}-GPU stock, {WINDOW_D} days)", "lines", data,
               x="compression", series="node", ordinal=True, fmt="sci",
               xlabel="Weight-broadcast compression over 1 Gbps (equivalently, link speed x compression)",
               ylabel="RL compute (FLOP)", x_fmt=lambda c: f"{c:g}x", series_fmt=lambda n: f"{n}-GPU inference nodes",
               guides=_walls(base, ROOF_COMPRESSIONS, WINDOW_D), marks=marks,
               caption="Each line follows the broadcast wall until it meets its node's decode wall, where more "
                       "compression stops helping. A bigger node raises the decode wall but not the broadcast wall, "
                       "so at the threat model's 16x every node size reaches the same ceiling. With 128-GPU nodes the "
                       "trainer's per-step gradient all-reduce binds before decode does.")


# --- Off-policy lag ---------------------------------------------------------------------------------
LAGS = (0, 1, 4, 16)


def _lag_label(k):
    return "on-policy" if k == 0 else f"max lag {k}"


def _lag_max(fig_id, title, opts, setup, caption):
    data = sweep({"stock": list(STOCKS), "max_lag": list(LAGS)},
                 lambda p: max_compute_lag(scenario(opts, setup), p["stock"], WINDOW_D, p["max_lag"]))
    return Fig(fig_id, title, "bars", data, x="stock", series="max_lag", ylabel="RL compute (FLOP)",
               xlabel="GPU stock", fmt="sci", refs=target_refs(), x_fmt=stock_label, series_fmt=_lag_label,
               caption=caption)


LAG_NOTE = ("Each lag budget k is spent at its best split between the broadcast interval and the rollout "
            "pipeline depth (max lag = k_broadcast + k_rollout - 1). The lag's sample-efficiency cost is not charged.")


@register("lag_dec", "2.1")
def lag_dec(opts):
    return _lag_max("2w", "Off-policy lag vs maximum RL compute: decentralised (180 days)", opts, "decentralised",
                    caption=LAG_NOTE + " Lag only helps once the latency walls bind; the gradient all-reduce "
                                       "caps it at long lags.")


@register("lag_cen", "2.1")
def lag_cen(opts):
    return _lag_max("2x", "Off-policy lag vs maximum RL compute: centralised (180 days)", opts, "centralised",
                    caption=LAG_NOTE + " " + CEN_NOTE)


# --- Steps, not FLOP --------------------------------------------------------------------------------
# A latency wall caps serial steps, not FLOP: FLOP per step is a batch choice, so these plot steps.
STEP_PROMPTS = (8, 32, 128, 512, 2048)                # x 512 responses: 4k ... 1M responses per step
STEP_ERS = (5_000, 10_000, 20_000, 40_000, 80_000, 160_000)


def _batch_label(b):
    return "1M" if b >= 1_048_576 else f"{b / 1024:g}k"


def _step_walls(cfg, window_d):
    """Steps in the window allowed by the broadcast (GPU-independent) and by the decode floor: rollout +
    verify with one sequence per inference node, which no number of extra nodes can shorten."""
    t = window_d * 86400
    one = simulate(cfg.build(cfg.train_gpus_per_node, cfg.gpus_per_node))
    n_seq = cfg.prompts_per_batch * cfg.responses_per_prompt * cfg.omega
    floor = simulate(cfg.build(2 * cfg.train_gpus_per_node, int(n_seq + 1) * cfg.gpus_per_node))
    return t / one.t_bc, t / floor.stages["rollout+verify"]


@register("steps_batch", "2.1")
def steps_batch(opts):
    data = sweep({"B": [p * 512 for p in STEP_PROMPTS], "setup": list(SETUPS)},
                 lambda p: max_compute(scenario(opts, p["setup"], prompts_per_batch=p["B"] // 512,
                                                responses_per_prompt=512), NODE_STOCK, WINDOW_D))
    bc, dec = _step_walls(scenario(opts, "decentralised"), WINDOW_D)
    lo, hi = data["B"].cat.categories[0], data["B"].cat.categories[-1]
    return Fig("2y", f"RL steps by batch size ({stock_label(NODE_STOCK)}-GPU stock, {WINDOW_D} days)", "lines",
               data.assign(value=data["steps"]), x="B", series="setup", fmt="count",
               xlabel="Batch (responses per step)", ylabel=f"RL steps in {WINDOW_D} days", x_fmt=_batch_label,
               series_fmt=str.capitalize,
               guides=((f"Decentralised latency wall ({fmt_count(min(bc, dec))} steps)",
                        ((lo, min(bc, dec)), (hi, min(bc, dec)))),),
               caption="FLOP per step grows with the batch; the number of steps does not. Decentralised steps "
                       "stay on the latency wall until the stock can no longer generate the batch in one wave. "
                       "Centralised steps fall with the batch because it is throughput-bound, so the "
                       "compute gap between the two is a gap in steps.")


@register("steps_length", "2.1")
def steps_length(opts):
    data = sweep({"er": list(STEP_ERS), "setup": list(SETUPS)},
                 lambda p: max_compute(scenario(opts, p["setup"], er=float(p["er"])), NODE_STOCK, WINDOW_D))
    walls = {er: _step_walls(scenario(opts, "decentralised", er=float(er)), WINDOW_D) for er in STEP_ERS}
    return Fig("2z", f"RL steps by mean response length ({stock_label(NODE_STOCK)}-GPU stock, {WINDOW_D} days)",
               "lines", data.assign(value=data["steps"]), x="er", series="setup", fmt="count",
               xlabel="Mean response length E[R] (tokens)", ylabel=f"RL steps in {WINDOW_D} days",
               x_fmt=lambda r: f"{r / 1000:g}k", series_fmt=str.capitalize,
               guides=(("Decode wall (one response per node; falls as 1/E[R])",
                        tuple((er, w[1]) for er, w in walls.items())),
                       ("Broadcast wall (16x over 1 Gbps; independent of E[R])",
                        tuple((er, w[0]) for er, w in walls.items()))),
               caption="Decentralised steps follow the lower of the two walls: the broadcast up to ~20k tokens, "
                       "then sequential decoding. Max response length is 2 x E[R]; above 64k it exceeds "
                       "Llama-3.1's 128k context window, so those points assume a longer-context model.")
