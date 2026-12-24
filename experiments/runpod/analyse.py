"""Local side of the RunPod campaign: plan and pre-register the model's predictions, then compare them with
what the pods measured. Runs on the laptop. Raw pod data lives in experiments/runpod/runs/<id>/ (copied back
with scp, not tracked); `archive` writes the compact, tracked copy in experiments/runpod/data/, which every
command reads when runs/ is absent (e.g. a fresh clone).

    python experiments/runpod/analyse.py plan [--price 3.0]       # predicted step, memory fit and cost of every run
    python experiments/runpod/analyse.py predict [ids] [--force]  # pre-register (writes predictions/<id>.json)
    python experiments/runpod/analyse.py compare <id>             # measured vs predicted, per stage
    python experiments/runpod/analyse.py decode                   # E1a vLLM sweep vs the decode roofline
    python experiments/runpod/analyse.py latency                  # small-batch ms/token + fit, speculative decoding
    python experiments/runpod/analyse.py ceiling                  # the paper's ceiling (k=2) at the measured efficiencies
    python experiments/runpod/analyse.py split                    # measured step vs gen:train split, vs the solver
    python experiments/runpod/analyse.py summary                  # every compared run in one table
    python experiments/runpod/analyse.py stages                   # every stage of every run, measured vs model
    python experiments/runpod/analyse.py rollouts                 # rollout time per batch, under both KV reservations
    python experiments/runpod/analyse.py moebench                 # MoE vs dense layer benchmark (one GPU)
    python experiments/runpod/analyse.py moewidth                 # MoE efficiency vs model width (one GPU)
    python experiments/runpod/analyse.py archive                  # runs/ -> data/ (compact copy for git)

Scenario mapping follows validation/extended/nemo_rl.scenario (same MFU 0.40 train / 0.30 inference,
bw_eff 0.85, cv 0.35 prior, 400 GB/s in-cluster broadcast, recomp_old=1 for the reference/old-policy
forward) so a RunPod row and a published NeMo-RL row are scored identically. Nothing here is fitted: the
'implied' factors in `compare` are read-outs, not inputs.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import glob
import gzip
import shutil
import hashlib
import json
import math
import re
import statistics as st
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import model  # noqa: E402
from specs import ModelSpec, Scenario, RLSpec, AlgoSpec, HWSpec, NetSpec, VerifySpec  # noqa: E402
from feasibility.models import MODELS  # noqa: E402
from feasibility.hardware import node_hw  # noqa: E402
from validation.extended.nemo_rl import QWEN3_32B, PROMPT_LEN, RECIPES  # noqa: E402
from contextlib import contextmanager  # noqa: E402
from specs import ModelSpec  # noqa: E402


@contextmanager
def patched(on=True):
    """on=False: decode reads p_active only (the model before ModelSpec.decode_read_params), for comparison."""
    orig = ModelSpec.decode_read_params
    if not on:
        ModelSpec.decode_read_params = lambda self, s: min(self.p_active + self.p_head, self.p_total)
    try:
        yield
    finally:
        ModelSpec.decode_read_params = orig
import runs  # noqa: E402

RAW = HERE / "runs"             # raw pod data, copied back from /workspace/runs (not tracked)
ARCHIVE = HERE / "data"         # compact tracked copy (`archive`)
DATA = RAW if RAW.is_dir() else ARCHIVE


def _read(f: Path) -> str | None:
    """Text of f, or of f.gz (the archive gzips the large files); None if neither exists."""
    if f.exists():
        return f.read_text()
    gz = f.with_name(f.name + ".gz")
    return gzip.decompress(gz.read_bytes()).decode() if gz.exists() else None
PRED = HERE / "predictions"
MFU_TRAIN, MFU_INF, BW_EFF, CV, NET_BW = 0.40, 0.30, 0.85, 0.35, 400e9
WARMUP = 2                      # steps discarded

# Qwen3 dense (HF config.json; p_active = non-embedding params, the repo's convention)
SPECS = {
    "Qwen/Qwen3-0.6B": ModelSpec(name="Qwen3-0.6B", is_moe=False, p_total=0.6e9, p_active=0.44e9, d_model=1024,
                                 n_layers=28, n_q_heads=16, n_kv_heads=8, head_dim=128, vocab=151936,
                                 tied_embeddings=True),
    "Qwen/Qwen3-1.7B": ModelSpec(name="Qwen3-1.7B", is_moe=False, p_total=1.7e9, p_active=1.4e9, d_model=2048,
                                 n_layers=28, n_q_heads=16, n_kv_heads=8, head_dim=128, vocab=151936,
                                 tied_embeddings=True),
    "Qwen/Qwen3-4B": ModelSpec(name="Qwen3-4B", is_moe=False, p_total=4.02e9, p_active=3.6e9, d_model=2560,
                               n_layers=36, n_q_heads=32, n_kv_heads=8, head_dim=128, vocab=151936,
                               tied_embeddings=True),
    "Qwen/Qwen3-8B": ModelSpec(name="Qwen3-8B", is_moe=False, p_total=8.19e9, p_active=6.95e9, d_model=4096,
                               n_layers=36, n_q_heads=32, n_kv_heads=8, head_dim=128, vocab=151936),
    "Qwen/Qwen3-14B": ModelSpec(name="Qwen3-14B", is_moe=False, p_total=14.8e9, p_active=13.2e9, d_model=5120,
                                n_layers=40, n_q_heads=40, n_kv_heads=8, head_dim=128, vocab=151936),
    "Qwen/Qwen3-32B": QWEN3_32B,
    # largest ungated dense model for the TP4/TP8 latency runs (untied embeddings: 2 x 152064 x 8192 = 2.5B)
    "Qwen/Qwen2.5-72B-Instruct": ModelSpec(name="Qwen2.5-72B", is_moe=False, p_total=72.7e9, p_active=70.2e9,
                                           d_model=8192, n_layers=80, n_q_heads=64, n_kv_heads=8, head_dim=128,
                                           vocab=152064),
    "Qwen/Qwen3-30B-A3B": MODELS["Qwen3-30B-A3B"],
}
PRICE = {"H100": 3.0, "H200": 4.0, "B200": 6.0}   # $/GPU-hour, rough RunPod on-demand; override with --price


# ---------------------------------------------------------------------------------------------------------
# Scenario + prediction
# ---------------------------------------------------------------------------------------------------------
# vLLM's gpu_memory_utilization: the share of HBM it takes (weights + KV cache). A run setting, not a fit:
# the quickstart sets 0.6, the v0.8.0 perf recipes 0.8, `vllm bench` defaults to 0.9.
GEN_MEM_UTIL = {"grpo_math_1B.yaml": 0.6}
GEN_MEM_UTIL_PERF, DECODE_MEM_UTIL = 0.8, 0.9


def inf_hw_kwargs(gpu, tp, util):
    kw = node_hw(gpu, tp)
    kw["node_hbm"] *= util
    return kw


# grpo_math_1B.yaml (the quickstart, DTensor trainer) is not in the perf-recipe table
QUICK_DEFAULTS = dict(vllm_tp=1, prompts_per_step=32, gens_per_prompt=16, train_gbs=512, max_total_seq=512, act_ckpt=0)


def recipe_val(run, field, rec_key):
    v = getattr(run, field)
    if v is not None:
        return v
    rec = RECIPES.get(("v0.8.0", run.recipe))
    return rec[rec_key] if rec else QUICK_DEFAULTS[rec_key]


def scenario(run: runs.Run, er: float, cv: float = CV, mfu_train=MFU_TRAIN, mfu_inf=MFU_INF, bw_eff=BW_EFF,
             net_bw=NET_BW, gen_gpus=None, prompt_len=None) -> Scenario:
    pl = round(prompt_len) if prompt_len else PROMPT_LEN
    gen = gen_gpus if gen_gpus is not None else run.gen_gpus
    n_tr = run.gpus - gen
    tp = int(recipe_val(run, "gen_tp", "vllm_tp"))
    P, G = int(recipe_val(run, "prompts", "prompts_per_step")), int(recipe_val(run, "gens", "gens_per_prompt"))
    gbs = int(recipe_val(run, "train_gbs", "train_gbs"))
    max_seq = int(recipe_val(run, "max_seq", "max_total_seq"))
    ckpt = int(bool(recipe_val(run, "act_ckpt", "act_ckpt")))
    gpn_tr = min(run.gpn, n_tr)
    return Scenario(
        name=f"runpod {run.id}", model=SPECS[run.model],
        rl=RLSpec(P, G, pl, er, cv, max_seq - pl, oversample_override=1.0),
        algo=AlgoSpec(recomp_act=ckpt, recomp_old=1, opt_steps=max(1, P * G // gbs), seqs_per_micro_per_gpu=1.0,
                      k_broadcast=0 if getattr(run, "sync", False) else 1,
                      k_rollout=1 if getattr(run, "sync", False) else max(1, run.max_age),
                      staleness=None if getattr(run, "sync", False) else max(1, run.max_age),
                      # FP8 rollout: 1-byte weights, 2x tensor throughput (as validation/extended/nemo_rl.py maps it)
                      **(dict(b_weights_inf=1.0, tput_mult_inf=2.0) if getattr(run, "gen_precision", None) == "fp8" else {}),
                      # FP8 KV cache: 1-byte KV; FP8 training: 2x trainer throughput (the paper's assumptions)
                      **(dict(b_kv=1.0) if getattr(run, "kv_dtype", None) == "fp8" else {}),
                      **(dict(tput_mult_train=2.0) if getattr(run, "train_precision", None) == "fp8" else {})),
        train_hw=HWSpec("train", n_nodes=n_tr // gpn_tr, gpus_per_node=gpn_tr, mfu=mfu_train, penalty_para=1.0,
                        n_shard=n_tr, **node_hw(run.gpu, gpn_tr)),
        inf_hw=HWSpec("inf", n_nodes=gen // tp, gpus_per_node=tp, mfu=mfu_inf, bw_eff=bw_eff,
                      **inf_hw_kwargs(run.gpu, tp, GEN_MEM_UTIL.get(run.recipe, GEN_MEM_UTIL_PERF))),
        net=NetSpec(bandwidth=net_bw, latency=0.01),
        verify=VerifySpec(mode="rule", seconds_per_rollout=0.01, n_verifier_workers=1024))


def sim(run, er, cv=CV, moe_fix=True, **kw) -> dict:
    sc = scenario(run, er, cv, **kw)
    with patched(moe_fix):
        r = model.simulate(sc)
    P, G = sc.rl.prompts_per_batch, sc.rl.responses_per_prompt
    return dict(t_step=r.t_step, rollout=r.stages["rollout+verify"], update=r.t_update, broadcast=r.t_bc,
                bottleneck=r.bottleneck, train_fits=r.mem.fits, train_mem_gb=r.mem.total / sc.train_hw.gpus_per_node / 1e9,
                inf_fits=r.ro.model_fits, seq_par=r.ro.seq_par, n_waves=r.ro.n_waves, decode_bound=r.ro.decode_bound,
                vol_bc=r.vol_bc, tok_s_gpu=P * G * (sc.rl.prompt_len + er) / (r.t_step * run.gpus))


def code_hash() -> str:
    h = hashlib.sha256()
    for p in ("model.py", "specs.py", "validation/extended/nemo_rl.py"):
        h.update((ROOT / p).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()[:16]


def er_grid(run):
    hi = int(recipe_val(run, "max_seq", "max_total_seq")) - PROMPT_LEN
    return [round(500 * (hi / 500) ** (i / 11)) for i in range(12)]


# ---------------------------------------------------------------------------------------------------------
# plan / predict
# ---------------------------------------------------------------------------------------------------------
def cmd_plan(a):
    print(f"Model as of code hash {code_hash()}; E[R] = each run's er_guess; cost = (overhead + steps x step) x GPUs x price\n")
    print(f"{'id':<11}{'GPUs':>5} {'gen:tr':>6} {'E[R]':>6} {'step s':>7} {'roll':>6} {'upd':>6} {'bc':>5}  "
          f"{'bound':<15}{'trainGB/GPU':>12} {'fits':>5} {'seq_par':>8} {'min':>5} {'$':>6}")
    tot = {}
    for r in runs.R:
        if not r.predict:
            continue
        try:
            p = sim(r, r.er_guess, moe_fix=True)
        except Exception as e:  # noqa: BLE001
            print(f"{r.id:<11} model error: {e}")
            continue
        over = 15 if r.nodes > 1 else 10
        mins = over + r.steps * p["t_step"] / 60
        cost = mins / 60 * r.gpus * (a.price or PRICE.get(r.gpu, 3.0))
        tot[r.phase] = tot.get(r.phase, 0) + cost
        fits = ("ok" if p["train_fits"] else "OOM?") + ("" if p["inf_fits"] else "/inf")
        print(f"{r.id:<11}{r.gpus:>5} {r.gen_gpus:>2}:{r.train_gpus:<3} {r.er_guess:>6.0f} {p['t_step']:>7.0f} "
              f"{p['rollout']:>6.0f} {p['update']:>6.0f} {p['broadcast']:>5.1f}  {p['bottleneck']:<15}"
              f"{p['train_mem_gb']:>12.0f} {fits:>5} {p['seq_par']:>8} {mins:>5.0f} {cost:>6.0f}")
    print("\nGPU-time by phase (runs only; add setup/debug time):", ", ".join(f"{k} ${v:.0f}" for k, v in tot.items()))
    print("Model trainer memory is ZeRO-3 at 12 B/param + activations; Megatron keeps fp32 grads (~18 B/param), so "
          "'ok' within ~25% of 80 GB is marginal.")


def cmd_predict(a):
    PRED.mkdir(exist_ok=True)
    ids = a.ids or [r.id for r in runs.R if r.predict]
    h = code_hash()
    for i in ids:
        run = runs.get(i)
        out = PRED / f"{i}.json"
        if out.exists() and not a.force:
            print(f"{i}: already pre-registered ({json.loads(out.read_text())['code_hash']}); --force to redo")
            continue
        grid = er_grid(run)
        curves = {}
        for fix in ([True, False] if SPECS[run.model].is_moe else [True]):
            pts = [sim(run, er, moe_fix=fix) for er in grid]
            curves["fix" if fix else "nofix"] = {k: [p[k] for p in pts] for k in ("t_step", "rollout", "update", "broadcast")}
        out.write_text(json.dumps(dict(id=i, code_hash=h, date=dt.datetime.now().isoformat(timespec="seconds"),
                                       run=asdict(run), cv=CV, er_grid=grid, curves=curves), indent=1))
        mid = sim(run, run.er_guess)
        print(f"{i}: pre-registered at {h}; at E[R]={run.er_guess:.0f} step {mid['t_step']:.0f}s ({mid['bottleneck']})")


def interp(grid, ys, x):
    if x <= grid[0]:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(zip(grid, ys), zip(grid[1:], ys[1:])):
        if x <= x1:
            f = (math.log(x) - math.log(x0)) / (math.log(x1) - math.log(x0))
            return y0 + f * (y1 - y0)
    return ys[-1]


# ---------------------------------------------------------------------------------------------------------
# measured data
# ---------------------------------------------------------------------------------------------------------
# stage -> regexes tried in order against the TensorBoard tags (first match wins; printed so it can be checked)
TAGS = {
    "step":       [r"timing/train/total_step_time$", r"total_step_time$", r"step_time$"],
    # Async runs don't log a generation duration (only exposed_generation, the trainer's wait). The batch's slowest
    # trajectory is the rollout-stage proxy; exact when the batch is one generation cohort (single wave).
    "generation": [r"^train/trajectory_duration_s/max$", r"timing/train/generation$", r"(^|/)generation$"],
    "gen_exposed": [r"timing/train/exposed_generation$"],
    "logprob":    [r"timing/train/policy_and_reference_logprobs$", r"logprob"],
    "train":      [r"timing/train/policy_training$", r"policy_training"],
    "refit":      [r"timing/train/prepare_for_generation/total$", r"timing/train/weight_sync$"],   # colocated / async
    "er":         [r"mean_gen_tokens_per_sample$", r"gen.*tokens.*mean", r"mean.*gen.*len"],
    "er_std":     [r"std_gen_tokens_per_sample$", r"gen.*tokens.*std"],
    "tok_s_gpu":  [r"^performance/tokens_per_sec_per_gpu$"],   # (prompt + generated) x samples / step / all GPUs
}


CUMULATIVE = {"starve": "efficiency/idle/buffer_starvation_s", "pause": "efficiency/idle/generation_limit_pause_s"}


def per_step_increase(series: dict) -> list:
    """Steady-step increments of a cumulative counter."""
    steps = sorted(series)
    inc = [series[b] - series[a] for a, b in zip(steps, steps[1:])]
    return inc[max(0, WARMUP - 1):] or inc


def load_metrics(d: Path) -> dict:
    by = {}
    for line in (_read(d / "metrics.jsonl") or "").splitlines():
        if line.strip():
            e = json.loads(line)
            by.setdefault(e["tag"], {})[e["step"]] = e["value"]
    return by


def pick(by: dict, stage: str):
    for rx in TAGS[stage]:
        hits = sorted(t for t in by if re.search(rx, t))
        if hits:
            return hits[0]
    return None


def steady(series: dict) -> list:
    steps = sorted(series)
    return [series[s] for s in steps[WARMUP:]] or [series[s] for s in steps]


def med_iqr(xs):
    if not xs:
        return float("nan"), float("nan")
    q = st.quantiles(xs, n=4) if len(xs) > 1 else [xs[0]] * 3
    return st.median(xs), q[2] - q[0]


def length_stats(d: Path, run) -> dict | None:
    """Per-sample lengths (pod/extract_lengths.py -> lengths.jsonl), steady steps only. Runs the extractor on
    the copied logs if the pod didn't."""
    f = d / "lengths.jsonl"
    if _read(f) is None and any(d.rglob("train_data_step*.jsonl")):
        import subprocess
        subprocess.run([sys.executable, str(HERE / "pod" / "extract_lengths.py"), str(d)], check=False)
    text = _read(f)
    if text is None:
        return None
    rows = [json.loads(x) for x in text.splitlines() if x.strip()]
    steps = sorted({r["step"] for r in rows})
    keep = set(steps[WARMUP:]) or set(steps)
    rows = [r for r in rows if r["step"] in keep]
    if not rows:
        return None
    g = sorted(r["gen"] for r in rows)
    pr = [r["prompt"] for r in rows if r["prompt"] is not None]
    max_seq = int(recipe_val(run, "max_seq", "max_total_seq"))
    mean = st.mean(g)
    cens = sum(1 for r in rows if r["prompt"] is not None and r["gen"] >= max_seq - r["prompt"] - 1) / len(rows)
    per = {}
    for r in rows:
        per.setdefault(r["step"], []).append(r["gen"])
    tail = st.mean(max(v) / st.mean(v) for v in per.values() if st.mean(v) > 0)
    q = lambda p: g[min(len(g) - 1, int(p * len(g)))]  # noqa: E731
    return dict(n=len(g), steps=len(per), er=mean, cv=st.pstdev(g) / mean if mean else 0.0, p50=q(0.5),
                p95=q(0.95), max=g[-1], prompt=st.mean(pr) if pr else None, censored=cens, tail_max_over_mean=tail)


def gpu_summary(d: Path) -> dict:
    rows = []
    for f in d.glob("gpu_*.csv"):
        with open(f) as fh:
            rows += [r for r in csv.DictReader(fh, skipinitialspace=True)]
    if not rows:
        return {}
    rows = rows[len(rows) // 10:]                       # drop start-up (model load)
    num = lambda k: [float(r[k]) for r in rows if r.get(k, "").replace(".", "", 1).isdigit()]  # noqa: E731
    p, u, m = num("power_w"), num("util_gpu"), num("mem_used_mib")
    return dict(power_w_mean=st.mean(p) if p else None, power_w_p95=sorted(p)[int(0.95 * len(p))] if p else None,
                util_mean=st.mean(u) if u else None, mem_gb_max=max(m) / 1024 if m else None)


def cmd_compare(a):
    d = DATA / a.id
    if _read(d / "metrics.jsonl") is None:
        sys.exit(f"{d}/metrics.jsonl missing: copy the run back (scp) and check export_tb.py ran")
    run = runs.Run(**json.loads((d / "run.json").read_text())) if (d / "run.json").exists() else runs.get(a.id)
    by = load_metrics(d)
    meas, used = {}, {}
    for stage in TAGS:
        t = pick(by, stage)
        if t:
            used[stage] = t
            meas[stage] = med_iqr(steady(by[t]))
    print(f"== {run.id}: {run.model}, {run.gpus}x {run.gpu}, gen {run.gen_gpus} : train {run.train_gpus}   "
          f"({len(steady(by[used['step']])) if 'step' in used else '?'} steady steps)")
    if "step" in used:
        xs = steady(by[used["step"]])
        mean = st.mean(xs)
        if abs(mean / meas["step"][0] - 1) > 0.05:
            # Rollout-bound async runs alternate long and short steps (batches finish in pairs): the median is
            # then not the throughput. Use the mean, which is total time / steps.
            print(f"  !! step times alternate (median {meas['step'][0]:.1f} s, mean {mean:.1f} s): using the mean")
            meas["step"] = (mean, meas["step"][1])
    buf = by.get("train/buffer_size")
    if buf and run.prompts:
        b = steady(buf)
        drop = (st.mean(b[:3]) - st.mean(b[-3:])) / run.prompts if len(b) >= 6 else 0.0
        if drop >= 0.75:
            print(f"  !! rollout buffer drained by ~{drop:.1f} batches over the window: the trainer was fed from a "
                  f"backlog, so the step time understates the sustained (generator) rate")
    print("tags used:", ", ".join(f"{k}={v}" for k, v in used.items()))
    missing = [k for k in ("step", "generation", "train", "er") if k not in used]
    if missing:
        print(f"!! no tag for {missing}: look at {d/'tags.txt'} and extend TAGS in analyse.py")
    L = length_stats(d, run)
    prompt = None
    if L:
        er, cv, prompt = L["er"], L["cv"], L["prompt"]
        print(f"lengths from {L['n']} samples over {L['steps']} steady steps: E[R] {er:.0f}, cv {cv:.2f}, "
              f"p50 {L['p50']:.0f}, p95 {L['p95']:.0f}, max {L['max']:.0f}; prompt "
              f"{prompt if prompt is None else round(prompt)}; censored at cap {100 * L['censored']:.1f}%; "
              f"per-step max/mean {L['tail_max_over_mean']:.2f}")
        if "er" in meas and abs(meas["er"][0] / er - 1) > 0.05:
            print(f"  !! TensorBoard mean {meas['er'][0]:.0f} differs from the per-sample mean by >5%: check "
                  f"lengths_meta.json (which field was read)")
        if L["censored"] > 0.05:
            print("  !! >5% of samples hit the length cap: E[R] is a lower bound for the policy's real length")
    else:
        er = meas["er"][0] if "er" in meas else run.er_guess
        cv = meas["er_std"][0] / er if "er_std" in meas and er else CV
        print(f"E[R] {er:.0f}" + (" (TensorBoard mean)" if "er" in meas else " (NOT measured: er_guess)") +
              f", cv {cv:.2f}" + (" (TensorBoard std)" if "er_std" in meas else " (prior)") +
              "  [no per-sample lengths]")

    if "gen_exposed" in meas:                      # async run: which side waited?
        st_ = med_iqr(per_step_increase(by[CUMULATIVE["starve"]]))[0] if CUMULATIVE["starve"] in by else float("nan")
        print(f"async: trainer waited {meas['gen_exposed'][0]:.1f} s/step for rollouts (exposed generation); "
              f"buffer starvation {st_:.1f} s/step -> measured binding stage: "
              f"{'ROLLOUT' if meas['gen_exposed'][0] > 0.1 * meas['step'][0] else 'UPDATE (generation hidden)'}")
        print(f"  rollout = slowest trajectory per batch ({used.get('generation')}): a lower bound on the batch's "
              f"generation time if it needed more than one wave")
    m_upd = sum(meas[k][0] for k in ("logprob", "train") if k in meas) or float("nan")
    m = dict(t_step=meas.get("step", (float("nan"),))[0], rollout=meas.get("generation", (float("nan"),))[0],
             update=m_upd, broadcast=meas.get("refit", (float("nan"),))[0])
    # Rollout-bound async run: the collector already generates the next batch(es) alongside this one, so a
    # trajectory's wall time overstates the per-batch generation time; the step time IS the batch's rollout time
    if "gen_exposed" in meas and meas["gen_exposed"][0] > 0.1 * m["t_step"]:
        print(f"  rollout-bound: rollout taken as the step time ({m['t_step']:.0f} s); slowest trajectory "
              f"{m['rollout']:.0f} s overlaps the next batch's generation")
        m["rollout"] = m["t_step"]
    preds = {}
    for fix in ([True, False] if SPECS[run.model].is_moe else [True]):
        preds["now" + ("" if fix else " nofix")] = sim(run, er, cv, moe_fix=fix, prompt_len=prompt)
    pre = PRED / f"{run.id}.json"
    if pre.exists():
        pj = json.loads(pre.read_text())
        c = pj["curves"]["fix"]
        preds["pre-reg"] = {k: interp(pj["er_grid"], c[k], er) for k in c}   # at the pre-registered cv/prompt
        if pj["code_hash"] != code_hash():
            print(f"note: model changed since pre-registration ({pj['code_hash']} -> {code_hash()}); both shown")
    else:
        print("note: no pre-registration for this run")

    print(f"\n{'stage':<10}{'measured':>10}" + "".join(f"{k:>14}" for k in preds) + "   meas/pred(now)")
    for k in ("t_step", "rollout", "update", "broadcast"):
        row = f"{k:<10}{m[k]:>10.1f}" + "".join(f"{p[k]:>14.1f}" for p in preds.values())
        print(row + f"   {m[k] / preds['now'][k]:.2f}x")
    p0 = preds["now"]
    tps = meas["tok_s_gpu"][0] if "tok_s_gpu" in meas else None
    sc = scenario(run, er, cv, prompt_len=prompt)
    tps_c = sc.rl.size_batch * (sc.rl.prompt_len + er) / (m["t_step"] * run.gpus)
    print(f"\ntok/s/GPU: measured {tps or tps_c:.0f}" + ("" if tps else " (computed)") + f", model {p0['tok_s_gpu']:.0f}")
    if run.published:
        pb = run.published
        print(f"published (NeMo): {pb['t_step']} s/step, {pb.get('tok_s_gpu')} tok/s/GPU at G-avg {pb.get('g_avg')}"
              f"  -> ours/published step {m['t_step'] / pb['t_step']:.2f}x")
    print("\nread-outs (not fitted; valid only for the stage's binding resource):")
    print(f"  trainer MFU implied   {MFU_TRAIN * p0['update'] / m['update']:.3f}   (assumed {MFU_TRAIN}; "
          f"{run.train_gpus} trainer GPUs)")
    print(f"  rollout scale implied {p0['rollout'] / m['rollout']:.2f}x of assumed "
          f"{'bw_eff ' + str(BW_EFF) if p0['decode_bound'] == 'memory' else 'mfu_inf ' + str(MFU_INF)} "
          f"(decode {p0['decode_bound']}-bound, {p0['n_waves']:.1f} waves, seq_par {p0['seq_par']})")
    if m["broadcast"] == m["broadcast"] and m["broadcast"] > 0:
        print(f"  refit bandwidth       {p0['vol_bc'] / m['broadcast'] / 1e9:.1f} GB/s effective "
              f"({p0['vol_bc'] / 1e9:.0f} GB moved; model assumes {NET_BW / 1e9:.0f} GB/s)")
    # The archive has no 1 Hz GPU logs: keep the power summary from the last compare
    g = gpu_summary(d) or (json.loads((d / "compare.json").read_text()).get("gpu", {})
                           if (d / "compare.json").exists() else {})
    if g:
        print(f"  GPU board power       mean {g['power_w_mean']:.0f} W, p95 {g['power_w_p95']:.0f} W; util "
              f"{g['util_mean']:.0f}%; peak mem {g['mem_gb_max']:.0f} GB")
    res = dict(id=run.id, er=er, cv=cv, prompt=prompt, lengths=L, measured=m, predicted=preds, gpu=g, tags=used,
               published=run.published, code_hash=code_hash())
    (d / "compare.json").write_text(json.dumps(res, indent=1, default=str))


# ---------------------------------------------------------------------------------------------------------
# decode sweep
# ---------------------------------------------------------------------------------------------------------
def cmd_decode(a):
    files = sorted(glob.glob(str(DATA / "decode" / "*.json")))
    if not files:
        sys.exit(f"no results in {DATA/'decode'}")
    print(f"{'model':<22}{'tp':>3}{'out':>7}{'n':>6}{'meas tok/s':>12}{'pred peak':>11}{'pred exp':>10}"
          f"{'meas/peak':>11}{'bound':>8}{'waves':>7}")
    for f in files:
        mt = re.match(r"(.+)_tp(\d+)_out(\d+)_n(\d+)(?:_q(\w+?))?(?:_kv(\w+?))?\.json", Path(f).name)
        if not mt:
            continue
        name, tp, out, n = mt.group(1), *map(int, mt.groups()[1:4])
        quant, kvd = mt.group(5), mt.group(6)
        prec = dict(b_weights_inf=1.0, tput_mult_inf=2.0) if quant == "fp8" else {}
        if kvd == "fp8":
            prec["b_kv"] = 1.0
        hf = f"Qwen/{name}"
        if hf not in SPECS:
            continue
        j = json.loads(Path(f).read_text())
        meas = n * out / j["elapsed_time"]                 # output tokens/s (the random dataset forces length)
        row = []
        for prov in ("peak", "expected"):
            for fix in ([True, False] if SPECS[hf].is_moe else [True]):
                sc = Scenario(
                    name="decode", model=SPECS[hf],
                    rl=RLSpec(n, 1, 512, out, 0.0, out, prefix_caching=False, oversample_override=1.0),
                    algo=AlgoSpec(kv_provisioning=prov, **prec),
                    train_hw=HWSpec("t", 1, gpus_per_node=8, **node_hw("H100", 8)),
                    inf_hw=HWSpec("inf", 1, gpus_per_node=tp, mfu=MFU_INF, bw_eff=BW_EFF,
                                  **inf_hw_kwargs("H100", tp, DECODE_MEM_UTIL)),
                    net=NetSpec(bandwidth=NET_BW), verify=VerifySpec())
                with patched(fix):
                    ro = model.rollout_terms(sc)
                row.append((prov, fix, n * out / ro.t_rollout, ro))
        peak = row[0]
        exp = next(r for r in row if r[0] == "expected" and r[1])
        extra = ""
        if SPECS[hf].is_moe:
            nofix = next(r for r in row if r[0] == "peak" and not r[1])
            extra = f"   (no MoE fix: {nofix[2]:.0f}, meas/that {meas / nofix[2]:.2f})"
        name_v = name + (f" q{quant}" if quant else "") + (f" kv{kvd}" if kvd else "")
        print(f"{name_v:<22}{tp:>3}{out:>7}{n:>6}{meas:>12.0f}{peak[2]:>11.0f}{exp[2]:>10.0f}{meas / peak[2]:>11.2f}"
              f"{peak[3].decode_bound:>8}{peak[3].n_waves:>7.1f}{extra}")
    print("\nmeas = n x out / elapsed (prefill included on both sides). 'peak' sizes KV for max context, 'expected' "
          "for the mean in-flight footprint; vLLM's paged KV sits between.")


def model_tpot(hf, tp, b, input_len, L1, L2, quant=None):
    """Model's time per output token at b sequences: the rollout-time difference between two forced lengths,
    as latency.py measures it (prefill cancels)."""
    prec = dict(b_weights_inf=1.0, tput_mult_inf=2.0) if quant == "fp8" else {}
    t = []
    for L in (L1, L2):
        sc = Scenario(name="latency", model=SPECS[hf],
                      rl=RLSpec(b, 1, input_len, L, 0.0, L, prefix_caching=False, oversample_override=1.0),
                      algo=AlgoSpec(**prec), train_hw=HWSpec("t", 1, gpus_per_node=8, **node_hw("H100", 8)),
                      inf_hw=HWSpec("inf", 1, gpus_per_node=tp, mfu=MFU_INF, bw_eff=BW_EFF,
                                    **inf_hw_kwargs("H100", tp, DECODE_MEM_UTIL)),
                      net=NetSpec(bandwidth=NET_BW), verify=VerifySpec())
        with patched(True):
            t.append(model.rollout_terms(sc).t_rollout)
    return (t[1] - t[0]) / (L2 - L1)


PAPER_MODEL_TPOT_MS = 17.8   # the runtime model's 405B TP16 bf16 time per token (weights / (0.85 x 3.35 TB/s))


def fit_tpot(recs):
    """Batch-1 decode law, fitted per precision by least squares:
        flat:  ms/token = a x (weight GB per GPU) + c x (2 all-reduces x layers, TP > 1) + f
        by TP: the same, with c = c0 + c1 x log2(TP)   (per-all-reduce cost rising with the TP degree)
    then extrapolated to Llama-3.1-405B at TP16 (the paper's 16-GPU inference node), at 1x / 2x / 3x the fitted
    all-reduce cost (TP16 spans two servers; the cross-node cost is not measured)."""
    import numpy as np
    pts = []
    for r in recs:
        if r["mode"] != "fixed" or r["model"] not in SPECS:
            continue
        for x in r["fixed"]:
            if x["batch"] == 1:
                s = SPECS[r["model"]]
                byt = 1 if r["quant"] == "fp8" else 2
                pts.append((r["quant"] or "bf16", s.p_total * byt / r["tp"] / 1e9, s.n_layers, r["tp"],
                            x["tpot_s"] * 1e3, f"{r['model'].split('/')[-1]} TP{r['tp']}"))
    if not pts:
        return
    p405, l405 = 405.9e9, 126          # Llama-3.1-405B
    print("\nbatch-1 decode fit (bf16 and FP8 fitted separately): ms/token = a x GB/GPU + c x 2L x [TP>1] + fixed")
    for q in ("bf16", "fp8"):
        P = [p for p in pts if p[0] == q]
        if len(P) < 5:
            continue
        y = np.array([p[4] for p in P])
        Xa = np.array([[p[1], 2 * p[2] * (p[3] > 1), 1] for p in P])
        Xb = np.array([[p[1], 2 * p[2] * (p[3] > 1), 2 * p[2] * math.log2(p[3]), 1] for p in P])
        ca, *_ = np.linalg.lstsq(Xa, y, rcond=None)
        cb, *_ = np.linalg.lstsq(Xb, y, rcond=None)
        ea, eb = y / (Xa @ ca), y / (Xb @ cb)
        ar = {tp: (cb[1] + cb[2] * math.log2(tp)) * 1e3 for tp in (2, 4, 8, 16)}
        print(f"  {q} ({len(P)} points)")
        print(f"    flat:  {ca[0]:.3f} ms/GB ({1 / ca[0] / 3.35:.2f} of peak bw), {ca[1] * 1e3:.1f} us per all-reduce, "
              f"{ca[2]:.2f} ms fixed; meas/fit {ea.min():.2f}-{ea.max():.2f}")
        print(f"    by TP: {cb[0]:.3f} ms/GB ({1 / cb[0] / 3.35:.2f} of peak bw), us per all-reduce "
              + " / ".join(f"TP{t} {v:.1f}" for t, v in ar.items()) + f" (TP16 extrapolated), {cb[3]:.2f} ms fixed; "
              f"meas/fit {eb.min():.2f}-{eb.max():.2f}")
        gb = p405 * (1 if q == "fp8" else 2) / 16 / 1e9
        for name, base, arc in (("flat", ca[0] * gb + ca[2], ca[1] * 2 * l405),
                                ("by TP", cb[0] * gb + cb[3], ar[16] / 1e3 * 2 * l405)):
            t = [base + m * arc for m in (1, 2, 3)]
            ref = PAPER_MODEL_TPOT_MS / (2 if q == "fp8" else 1)
            print(f"    405B TP16 ({name}): " + " / ".join(f"{v:.1f}" for v in t)
                  + f" ms at 1x / 2x / 3x all-reduce cost = " + " / ".join(f"{ref / v:.2f}" for v in t)
                  + f" of the model's {ref:.1f} ms")


def cmd_ceiling(a):
    """The paper's ceiling (Llama-3.1-405B, 180 d, flat 128 x 512 batch, 1 Gbps, 16x) re-solved at the
    measured efficiencies, through the solver's own knobs: decode efficiency as `inf_bw_mult` (relative to the
    model's bw_eff 0.85 with no TP latency), speculative decoding as a further x2 on it, WAN goodput as a
    fraction of the link, FP8 as 1-byte weights and KV with 2x compute. Maximum staleness k = 2 (and k = 1 for
    comparison), each at its best (k_rollout, k_broadcast) split; the last column is the GPUs for Grok-4 scale."""
    from analysis.scenarios import scenario, Options, TARGETS
    from feasibility.solver import best_lag_split, evaluate, steps_and_c_rl
    from feasibility.config import with_cfg
    window = 180 * 86400
    opts = Options(batch_mode="flat")
    cases = [("modelled (paper default)", {}),
             ("trainer MFU 0.30 (unchanged ceiling)", dict(mfu_train=0.30)),
             ("trainer MFU 0.20", dict(mfu_train=0.20))]
    cases += [(f"decode x{m}", dict(inf_bw_mult=m)) for m in (0.8, 0.72, 0.6, 0.5)]
    cases += [(f"decode x{m} + spec decode x2", dict(inf_bw_mult=2 * m)) for m in (0.72, 0.5)]
    cases += [(f"decode x0.6 + spec x2, WAN goodput {u}", dict(inf_bw_mult=1.2, wan_mbps=1000 * u)) for u in (0.72, 0.88)]
    fp8 = dict(b_weights_inf=1, b_kv=1, inf_flop_mult=2)
    cases += [("FP8 as modelled", fp8)]
    cases += [(f"FP8, decode x{m} of the FP8 model", {**fp8, "inf_bw_mult": m}) for m in (0.54, 0.41)]
    cases += [(f"FP8, decode x{m} + spec x2", {**fp8, "inf_bw_mult": 2 * m}) for m in (0.54, 0.41)]
    cases += [(f"WAN goodput {u}", dict(wan_mbps=1000 * u)) for u in (0.72, 0.88)]
    print(f"{'case':<42}{'k=2':>9}{'GPUs':>7}{'step s':>8}{'rollout':>9}{'bcast':>7}{'update':>8}  {'k_r,k_b':<9}{'binds':<16}"
          f"{'k=1':>9}  GPUs for 2.5e26")
    for label, over in cases:
        cfg = scenario(opts, "decentralised", **over)
        two, one = best_lag_split(cfg, 2), best_lag_split(cfg, 1)
        op = two["result"]
        c2, c1 = (steps_and_c_rl(b["result"], window)[1] for b in (two, one))
        grok = best_lag_split(with_cfg(cfg, target_c_rl=TARGETS["Grok-4"]), 2, solve=lambda c: evaluate(c, window),
                              score=lambda e: e["gpus"] if e["feasible"] else float("inf"))
        print(f"{label:<42}{c2:>9.3g}{op['gpus'] / 1e3:>6.0f}k{op['t_step']:>8.0f}{op['t_rollout']:>9.0f}{op['t_broadcast']:>7.0f}"
              f"{op['t_update']:>8.0f}  {two['k_rollout']},{two['k_broadcast']:<7}{op['bottleneck']:<16}{c1:>9.3g}  "
              f"{format(grok['result']['gpus'], ',') if grok else 'out of reach'}")
    print("\ndecode multipliers: x0.72-0.80 = the batch-1 fit at TP16 with intra-node all-reduce cost, x0.5-0.67 = 2-3x "
          "that cost across nodes (`latency`); FP8 x0.41-0.54 = the FP8 fit against the model's FP8 time. Update tracks "
          "the step because the solver sizes the trainer to the binding stage.")


def cmd_latency(a):
    files = sorted(glob.glob(str(DATA / "decode_latency" / "*.json")))
    if not files:
        sys.exit(f"no results in {DATA / 'decode_latency'}")
    recs = [json.loads(Path(f).read_text()) for f in files]
    tp1 = {}                         # baseline: the smallest TP measured for that model, precision and batch
    for r in sorted((r for r in recs if r["mode"] == "fixed"), key=lambda r: -r["tp"]):
        for x in r["fixed"]:
            tp1[(r["model"], r["quant"], x["batch"])] = (r["tp"], x["tpot_s"])
    print("fixed lengths (random prompts, greedy): time per output token")
    print(f"{'model':<16}{'tp':>3}{'prec':>6}{'b':>4}{'meas ms':>9}{'model ms':>10}{'meas/model':>11}"
          f"{'vs TP1':>8}{'ideal':>7}")
    for r in recs:
        if r["mode"] != "fixed" or r["model"] not in SPECS:
            continue
        for x in r["fixed"]:
            m = x["tpot_s"]
            p = model_tpot(r["model"], r["tp"], x["batch"], x["input_len"], *x["lens"], quant=r["quant"])
            t0, base = tp1.get((r["model"], r["quant"], x["batch"]), (r["tp"], None))
            sc = f"{m / base:>8.2f}{t0 / r['tp']:>7.2f}" if base and r["tp"] > t0 else ""
            print(f"{r['model'].split('/')[-1]:<16}{r['tp']:>3}{r['quant'] or 'bf16':>6}{x['batch']:>4}"
                  f"{m * 1e3:>9.2f}{p * 1e3:>10.2f}{m / p:>11.2f}{sc}")
    print("\nmeas/model > 1: slower than the model (it assumes bw_eff "
          f"{BW_EFF} and no TP communication). 'vs TP1' = time relative to the same model at its smallest measured TP; ideal = that TP / TP.")
    fit_tpot(recs)
    real = [r for r in recs if r["mode"] == "real"]
    if real:
        base = {(r["model"], r["tp"], x["batch"]): x["tok_s_per_seq"] for r in real if not r["spec"] or r["spec"] == "none"
                for x in r["real"]}
        print("\nreal math prompts (temperature 1, thinking): output tok/s per sequence")
        print(f"{'model':<16}{'tp':>3}{'spec':>10}{'b':>4}{'tok/s/seq':>11}{'speed-up':>10}{'accept':>8}")
        for r in real:
            for x in r["real"]:
                b0 = base.get((r["model"], r["tp"], x["batch"]))
                sp = (r["spec"] or "none").split(":")[0]
                acc = f"{x['acceptance']:.2f}" if x.get("acceptance") is not None else "-"
                print(f"{r['model'].split('/')[-1]:<16}{r['tp']:>3}{sp:>10}{x['batch']:>4}{x['tok_s_per_seq']:>11.0f}"
                      f"{(x['tok_s_per_seq'] / b0 if b0 else float('nan')):>10.2f}{acc:>8}")
        print("\nThe paper's speculative-decoding sensitivity assumes 2x decode.")
    nat = [r for r in recs if r["mode"] == "natural" and r["model"] in SPECS]
    if nat:
        print("\nnatural lengths (32 math prompts x G samples, temperature 1, one batch): output tok/s, and the model "
              "at the measured E[R]/cv/prompt\nunder peak vs expected KV sizing")
        print(f"{'model':<16}{'prec':>8}{'tp':>3}{'cap':>7}{'E[R]':>7}{'cv':>6}{'max':>7}{'cens%':>7}{'meas':>8}"
              f"{'peak':>8}{'exp':>8}{'meas/peak':>10}{'meas/exp':>9}")
        for r in nat:
            x = r["natural"]
            g = x["gen_lens"]
            er, cv, pl = st.mean(g), st.pstdev(g) / st.mean(g), st.mean(x["prompt_lens"])
            pred = {}
            for prov in ("peak", "expected"):
                sc = Scenario(name="natural", model=SPECS[r["model"]],
                              rl=RLSpec(x["prompts"], x["gens"], round(pl), er, cv, x["max_tokens"],
                                        oversample_override=1.0),
                              algo=AlgoSpec(kv_provisioning=prov,
                                            **(dict(b_weights_inf=1.0, tput_mult_inf=2.0) if r["quant"] == "fp8" else {}),
                                            **(dict(b_kv=1.0) if r.get("kv_dtype") == "fp8" else {})),
                              train_hw=HWSpec("t", 1, gpus_per_node=8, **node_hw("H100", 8)),
                              inf_hw=HWSpec("inf", 1, gpus_per_node=r["tp"], mfu=MFU_INF, bw_eff=BW_EFF,
                                            **inf_hw_kwargs("H100", r["tp"], r.get("mem", DECODE_MEM_UTIL))),
                              net=NetSpec(bandwidth=NET_BW), verify=VerifySpec())
                with patched(True):
                    pred[prov] = len(g) * er / model.rollout_terms(sc).t_rollout
            m = x["out_tok_s"]
            prec = ("w8" if r["quant"] == "fp8" else "") + ("kv8" if r.get("kv_dtype") == "fp8" else "") or "bf16"
            print(f"{r['model'].split('/')[-1]:<16}{prec:>8}{r['tp']:>3}{x['cap']:>7}{er:>7.0f}{cv:>6.2f}{max(g):>7}"
                  f"{100 * x['censored']:>7.1f}{m:>8.0f}{pred['peak']:>8.0f}{pred['expected']:>8.0f}"
                  f"{m / pred['peak']:>10.2f}{m / pred['expected']:>9.2f}")
        print("\nThe model assumes every sequence runs to E[R] in waves; one batch also ends on its longest sample "
              "(the tail), which the model doesn't charge.")


# ---------------------------------------------------------------------------------------------------------
# split sweep
# ---------------------------------------------------------------------------------------------------------
SPLIT = ["s4b-g2", "d4b", "s4b-g6", "s4b-g7"]


def cmd_split(a):
    meas = {}
    for i in SPLIT:
        c = DATA / i / "compare.json"
        if c.exists():
            j = json.loads(c.read_text())
            meas[runs.get(i).gen_gpus] = (j["measured"]["t_step"], j["er"], i)
    if not meas:
        sys.exit("run `compare` on the split runs first")
    er = st.mean(v[1] for v in meas.values())
    base = runs.get("d4b")
    print(f"Qwen3-4B, 8 GPUs, mean measured E[R] {er:.0f}\n{'gen':>4}{'train':>6}{'measured s':>12}{'model s':>10}  bound")
    best_m = min(meas, key=lambda g: meas[g][0])
    pred = {}
    for g in range(1, 8):
        # A measured split is predicted from its own run config and E[R] (as `compare` does: some runs add
        # activation checkpointing or a smaller log-prob micro-batch to fit); unmeasured splits use d4b's.
        try:
            p = sim(runs.get(meas[g][2]), meas[g][1]) if g in meas else sim(base, er, gen_gpus=g)
        except Exception:  # noqa: BLE001
            continue
        pred[g] = p["t_step"]
        mm = f"{meas[g][0]:>12.0f}" if g in meas else f"{'':>12}"
        print(f"{g:>4}{8 - g:>6}{mm}{p['t_step']:>10.0f}  {p['bottleneck']}")
    best_p = min(pred, key=pred.get)
    print(f"\noptimal split: measured gen={best_m} (of those run), model gen={best_p}")


STAGE_RUNS = ["d4b", "d8b", "d14b", "s4b-g2", "s4b-g6", "s4b-g7", "l8b", "d8b-2n", "d32b-4n", "m30-4n", "m30-3n",
              "m30-4n-tcp"]


def cmd_stages(a):
    """Every stage of every compared run, measured vs model (now), not just the binding one. The update is split
    as the model counts it: log-prob pass = recomp_old forward-equivalents of the (3 + recomp_act + recomp_old)
    total, training = the rest. Rollout: the step for rollout-bound runs; for update-bound runs the slowest
    trajectory capped at the step (generation then runs alone after each weight update, so that is one batch's
    generation time). NeMo's generation tok/s is per step wall time, so it can't be used there."""
    print(f"{'run':<11}{'bound':>8}  {'step m/p':>16}  {'rollout m/p':>16}  {'logprob m/p':>16}  {'train m/p':>16}"
          f"  {'refit m/p':>10}  trainer layout")
    for i in STAGE_RUNS:
        d = DATA / i
        if not (d / "compare.json").exists():
            continue
        c = json.loads((d / "compare.json").read_text())
        run = runs.Run(**json.loads((d / "run.json").read_text()))
        by = load_metrics(d)
        med = lambda t: st.median(steady(by[t])) if t in by else float("nan")  # noqa: E731
        sc = scenario(run, c["er"], c["cv"], prompt_len=c["prompt"])
        p = sim(run, c["er"], c["cv"], prompt_len=c["prompt"])
        coef = 3 + sc.algo.recomp_act + sc.algo.recomp_old
        m = c["measured"]
        rollout_bound = med("timing/train/exposed_generation") > 0.1 * m["t_step"]
        roll = m["t_step"] if rollout_bound else min(m["rollout"], m["t_step"])
        cells = [(m["t_step"], p["t_step"]), (roll, p["rollout"]),
                 (med("timing/train/policy_and_reference_logprobs"), p["update"] * sc.algo.recomp_old / coef),
                 (med("timing/train/policy_training"), p["update"] * (3 + sc.algo.recomp_act) / coef)]
        f = lambda x, y: f"{x:5.0f}/{y:<5.0f}{x / y:5.2f}"  # noqa: E731
        lay = f"TP{run.train_tp or '?'} PP{run.train_pp or '?'}" + (f" EP{run.train_ep}" if run.train_ep else "")
        lay = lay if run.train_tp else "recipe"
        print(f"{i:<11}{'rollout' if rollout_bound else 'update':>8}  " + "  ".join(f(x, y) for x, y in cells)
              + f"  {m['broadcast']:4.1f}/{p['broadcast']:<4.1f}  {lay}{' ckpt' if sc.algo.recomp_act else ''}")
    print("\nm/p = measured / model (s). Rollout in update-bound runs is the slowest trajectory, capped at the step.")


def cmd_rollouts(a):
    """Rollout time per batch, measured the same way in every run: the first two batches start together on the initial
    weights, before any trainer update, so half the time until both finish is one batch's share of the generators.
    (Later trajectories overlap the next batch, so their durations overstate it.) Against the model reserving KV
    for the longest response (peak, the default) and for the mean amount in use (expected: prompt + E[R] / 2)."""
    print(f"{'run':<11}{'batch 1, 2 (s)':>15}{'per batch':>10}{'step':>6}{'peak':>6}{'expected':>9}{'err peak':>9}{'err exp':>8}"
          f"{'step err peak / exp':>21}")
    for i in STAGE_RUNS:
        d = DATA / i
        c = json.loads((d / "compare.json").read_text())
        run = runs.Run(**json.loads((d / "run.json").read_text()))
        traj = load_metrics(d)["train/trajectory_duration_s/max"]
        first = [traj[s] for s in sorted(traj)[:2]]
        m, step = max(first) / 2, c["measured"]["t_step"]
        sc = scenario(run, c["er"], c["cv"], prompt_len=c["prompt"])
        res = [model.simulate(replace(sc, algo=replace(sc.algo, kv_provisioning=k))) for k in ("peak", "expected")]
        roll = [r.stages["rollout+verify"] for r in res]
        print(f"{i:<11}{first[0]:>8.0f},{first[1]:>6.0f}{m:>10.0f}{step:>6.0f}{roll[0]:>6.0f}{roll[1]:>9.0f}"
              f"{roll[0] / m - 1:>+9.0%}{roll[1] / m - 1:>+8.0%}{res[0].t_step / step - 1:>+13.0%} /{res[1].t_step / step - 1:>+5.0%}")


def cmd_moebench(a):
    """pod/moe_layer_bench.py results: MoE vs dense layer stacks with equal active FLOPs, one GPU."""
    files = sorted(glob.glob(str(DATA / "moe_bench" / "*.json")))
    if not files:
        sys.exit(f"no results in {DATA / 'moe_bench'}")
    R = {Path(f).stem: json.loads(Path(f).read_text()) for f in files}
    print(f"{'config':<18}{'tokens':>7}{'tok/exp':>8}{'fwd ms':>8}{'MFU fwd':>8}{'train ms':>9}{'MFU train':>10}"
          f"{'attn eff':>9}{'MLP eff':>8}{'GPU busy f/t':>14}")
    for k, r in R.items():
        busy = f"{r['kernels_fwd']['gpu_busy_frac']:.0%}/{r['kernels_train']['gpu_busy_frac']:.0%}"
        print(f"{k:<18}{r['tokens']:>7}{(r['tokens_per_expert'] or '-'):>8}{r['fwd_ms']:>8.1f}{r['mfu_fwd']:>8.3f}"
              f"{r['train_ms']:>9.1f}{r['mfu_train']:>10.3f}{r['attn_eff_fwd']:>9.3f}{r['mlp_eff_fwd']:>8.3f}{busy:>14}")
    print("\nMLP eff: MLP FLOPs / time in the expert GEMMs (MoE) or the dense MLP, forward. GPU busy: kernel time / wall.")
    for k, r in R.items():
        if not k.startswith("moe"):
            continue
        d = R.get("dense_b" + k.rsplit("_b", 1)[1].split("_cap")[0])
        print(f"\n{k} forward, ms (all layers): " + ", ".join(f"{m} {v:.1f}" for m, v in r["fwd_modules_ms"].items()))
        if d:
            extra = r["fwd_modules_ms"]["mlp"] - d["fwd_modules_ms"]["mlp"]
            print(f"  MoE MLP block vs dense MLP: {r['fwd_modules_ms']['mlp']:.1f} vs {d['fwd_modules_ms']['mlp']:.1f} ms "
                  f"(+{extra:.1f}); whole step fwd {r['fwd_ms'] / d['fwd_ms']:.2f}x, train {r['train_ms'] / d['train_ms']:.2f}x dense")
        for lab in ("kernels_fwd", "kernels_train"):
            kc = r[lab]
            tot = kc["gpu_busy_ms"]
            print(f"  {lab[8:]:<6} kernel time by class: " + ", ".join(
                f"{c} {100 * v / tot:.0f}%" for c, v in kc["classes"].items() if v / tot >= 0.02))
    hosted = {k: r for k, r in R.items() if "host_fwd" in r}
    if hosted:
        print("\nhost side (CPU profile; wall is inflated by the profiler): time blocked on the GPU, syncs and launches")
        print(f"{'config':<18}{'pass':>6}{'wall ms':>9}{'blocked ms':>11}{'blocked %':>10}{'syncs/layer':>12}"
              f"{'launch/layer':>13}{'act kB/tok/layer':>17}")
        for k, r in hosted.items():
            for lab in ("fwd", "train"):
                h = r[f"host_{lab}"]
                mem = f"{r['memory']['act_bytes_per_token_layer'] / 1e3:>17.1f}" if lab == "train" else ""
                print(f"{k:<18}{lab:>6}{h['wall_ms_profiled']:>9.1f}{h['host_blocked_ms']:>11.1f}"
                      f"{100 * h['host_blocked_frac']:>9.0f}%{h['syncs_per_layer']:>12.1f}{h['launches_per_layer']:>13.0f}{mem}")
        print("GPU idle with the host rarely blocked = launch/Python-bound; idle with the host often blocked = sync-bound. "
              "The capacity (_cap) runs remove the per-layer sync.")
    # Fixed cost per micro-batch: forward time vs tokens at batch 1 (seq 512-4096) -> intercept and per-token slope
    for mode in ("moe16", "dense"):
        pts = sorted((r["tokens"], r["fwd_ms"], r["train_ms"]) for k, r in R.items()
                     if k.startswith(mode + "_b1") and "_cap" not in k and "_g" not in k)
        if len(pts) >= 3:
            print(f"\n{mode}, batch 1, seq 512-4096 (4 layers): time = fixed + per-token x tokens")
            for i, lab in ((1, "forward"), (2, "fwd+bwd")):
                xs, ys = [p[0] for p in pts], [p[i] for p in pts]
                mx, my = st.mean(xs), st.mean(ys)
                b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
                c = my - b * mx
                print(f"  {lab:<8} fixed {c:6.1f} ms ({c / 4:.2f} ms per layer), {b * 1e3:.2f} ms per 1k tokens; "
                      f"fixed share at 4k tokens {c / (c + b * 4096):.0%}, at 16k {c / (c + b * 16384):.0%}")
            print("  (attention grows faster than linearly with seq, so the fit slightly overstates the fixed part)")
    # Memory: the real EP8 x PP2 trainer GPU, from one EP8 rank's measured activation bytes (moe16)
    acts = sorted(r["memory"]["act_bytes_per_token_layer"] for k, r in R.items()
                  if k.startswith("moe16") and "memory" in r and "_cap" not in k and "_s" not in k)   # 4k sequences
    if acts:
        lo, hi = acts[0], acts[-1]
        routed = 48 * 128 * 3 * 2048 * 768 / 16          # expert params per GPU (EP8 x PP2)
        dense = 24 * 19.2e6 + 151936 * 2048              # attention + router per stage, plus embedding or LM head
        static = routed * 18 + dense * (6 + 12 / 8)      # bf16 param + fp32 grad + fp32 Adam (+master); dense parts sharded by DP 8
        print(f"\nreal trainer GPU (Qwen3-30B-A3B, EP8 x PP2, 24 layers per stage), estimate: static ~{static / 1e9:.0f} GB "
              f"(weights, fp32 grads, Adam; distributed optimizer); activations {lo / 1e3:.0f}-{hi / 1e3:.0f} kB/token/layer "
              f"measured (moe16 at 4k-token sequences)")
        for tm in (4096, 8192, 16384):
            a_lo, a_hi = (x * 24 * tm * 2 / 1e9 for x in (lo, hi))   # 1F1B with PP2: stage 0 holds 2 micro-batches
            logits = tm * 151936 * 4 / 1e9                 # fp32 logits on the last stage
            print(f"  {tm // 1024:>2}k-token micro-batch: activations ~{a_lo:.0f}-{a_hi:.0f} GB (+ ~{logits:.0f} GB logits on the "
                  f"last stage) -> ~{static / 1e9 + a_lo:.0f}-{static / 1e9 + a_hi:.0f} GB of 80")
        print("  rough: excludes allocator fragmentation, NCCL/EP buffers and workspace (several GB)")
    gr = {k: r["graph"] for k, r in R.items() if "graph" in r}
    if gr:
        print("\nCUDA-graph replay of the same block, same process (eager -> graph)")
        print(f"{'config':<24}{'pass':>6}{'eager ms':>10}{'graph ms':>10}{'speed-up':>9}{'MFU eager':>10}{'MFU graph':>10}")
        for k, x in gr.items():
            if "error" in x:
                print(f"{k:<24}{x['pass_']:>6}   FAILED: {x['error'][:150]}")
                continue
            print(f"{k:<24}{x['pass_']:>6}{x['eager_ms']:>10.1f}{x['graph_ms']:>10.1f}{x['speedup']:>8.2f}x"
                  f"{x['mfu_eager']:>10.3f}{x['mfu_graph']:>10.3f}")
        print("If the host-overhead explanation holds, moe16 at 4k tokens gains far more than at 16k, and lands near "
              "its 16k efficiency (~0.4).")
    print("\nSession C reference (NeMo trainer, EP8 x PP2): log-prob pass ~0.16 of peak, training ~0.12; dense 32B "
          "~0.38 / ~0.34. moe16 = one EP8 rank's slice (16 local experts, ~T/2 tokens each); moe at batch 8 has the same "
          "tokens per expert but 128 GEMM pieces.")


def cmd_moewidth(a):
    """pod/moe_width.sh: one EP rank's layer slice of Qwen3-30B-A3B / Qwen3-235B-A22B / DeepSeek-V3 on one GPU, at
    NeMo's 4k-token micro-batch: eager (dropless), sync-free + CUDA graphs, the 16k GPU-bound reference, dense control."""
    files = sorted(glob.glob(str(DATA / "moe_width" / "*.json")))
    if not files:
        sys.exit(f"no results in {DATA / 'moe_width'}")
    R = {Path(f).stem: json.loads(Path(f).read_text()) for f in files}
    names = {"q30": "Qwen3-30B-A3B", "q235": "Qwen3-235B-A22B", "dsv3": "DeepSeek-V3"}
    g = lambda k, f: R[k][f] if k in R and f in R[k] else None  # noqa: E731
    fmt = lambda v: f"{v:.2f}" if isinstance(v, (int, float)) else "  - "  # noqa: E731
    print("Efficiency (fraction of bf16 peak, layer FLOPs) of one expert-parallel rank's slice; fwd / fwd+bwd\n")
    print(f"{'model':<17}{'MoE 4k eager':>14}{'busy':>6}{'MoE 4k graph':>14}{'MoE 16k':>13}{'dense 4k':>13}"
          f"{'dense 16k':>13}{'MoE/dense 4k':>14}{'graphed':>13}")
    for arch in ("q30", "q235", "dsv3"):
        e = f"{arch}_moe16_b1"
        if e not in R:
            continue
        gf, gt = R.get(f"{arch}_moe16_b1_cap1.0_gfwd", {}).get("graph", {}), R.get(f"{arch}_moe16_b1_cap1.0_gtrain", {}).get("graph", {})
        d1, d4, m4 = f"{arch}_dense_b1", f"{arch}_dense_b4", f"{arch}_moe16_b4_cap1.0"
        busy = R[e]["kernels_fwd"]["gpu_busy_frac"]
        ratio = (g(e, "mfu_fwd") / g(d1, "mfu_fwd"), g(e, "mfu_train") / g(d1, "mfu_train")) if g(d1, "mfu_fwd") else (None, None)
        gratio = (gf.get("mfu_graph", 0) / g(d1, "mfu_fwd"), gt.get("mfu_graph", 0) / g(d1, "mfu_train")) \
            if g(d1, "mfu_fwd") and gf.get("mfu_graph") and gt.get("mfu_graph") else (None, None)
        pair = lambda x, y: f"{fmt(x)} / {fmt(y)}"  # noqa: E731
        print(f"{names[arch]:<17}{pair(g(e, 'mfu_fwd'), g(e, 'mfu_train')):>14}{busy:>6.0%}"
              f"{pair(gf.get('mfu_graph'), gt.get('mfu_graph')):>14}{pair(g(m4, 'mfu_fwd'), g(m4, 'mfu_train')):>13}"
              f"{pair(g(d1, 'mfu_fwd'), g(d1, 'mfu_train')):>13}{pair(g(d4, 'mfu_fwd'), g(d4, 'mfu_train')):>13}"
              f"{pair(*ratio):>14}{pair(*gratio):>13}")
    print("\nbusy = GPU-busy share of the eager 4k forward. MoE/dense = eager MoE as a fraction of the dense control at "
          "4k; 'graphed' = the same with the MoE pass as a CUDA graph.")
    print("\nhost overhead per layer and graph correctness:")
    for arch in ("q30", "q235", "dsv3"):
        for p_ in ("fwd", "train"):
            r = R.get(f"{arch}_moe16_b1_cap1.0_g{p_}")
            if not r or "graph" not in r:
                continue
            gr = r["graph"]
            if "error" in gr:
                print(f"  {names[arch]:<17}{p_:<6} graph FAILED: {gr['error'][:150]}")
                continue
            saved = (gr["eager_ms"] - gr["graph_ms"]) / r["args"]["layers"]
            chk = ", ".join(f"{k.split('[')[0]} {v:.0e}" for k, v in (gr.get("check") or {}).items() if v is not None)
            print(f"  {names[arch]:<17}{p_:<6} eager {gr['eager_ms']:6.1f} -> graph {gr['graph_ms']:6.1f} ms "
                  f"({gr['speedup']:.2f}x; {saved:.2f} ms saved per layer); graph vs eager: {chk or 'no check'}")
    print("\nSession C (NeMo, Qwen3-30B-A3B, EP8 x PP2): trainer 0.13 vs dense 32B 0.37 (ratio ~0.35). Relative "
          "errors ~1e-3 are bf16 noise; ~1 would mean the graph skipped work.")


def cmd_fp8width(a):
    """pod/fp8_width.sh: FP8 (Transformer Engine) vs bf16 training speed-up for dense layers of increasing width and
    the MoE slices, forward (log-prob pass) and fwd+bwd (training). The model assumes 2x (tput_mult_train)."""
    d = DATA / "fp8_width"
    R = {Path(f).stem: json.loads(Path(f).read_text()) for f in glob.glob(str(d / "*.json"))}
    if not R:
        sys.exit(f"no results in {d}")
    names = {"q4b": "Qwen3-4B", "q32b": "Qwen3-32B", "l70b": "Llama 3.1 70B", "l405tp8": "Llama 405B, TP8 rank",
             "dsv3": "DeepSeek-V3 MoE slice", "q30": "Qwen3-30B-A3B MoE slice"}
    hidden = {"q4b": 2560, "q32b": 5120, "l70b": 8192, "l405tp8": 16384, "dsv3": 7168, "q30": 2048}

    def sp(base, other, f):
        return R[base][f] / R[other][f] if base in R and other in R else None
    fmt = lambda v: f"{v:.2f}x" if v else "   -  "  # noqa: E731
    print("FP8 speed-up over bf16 (time ratio), forward / fwd+bwd. bf16 efficiency = fraction of bf16 peak.\n")
    print(f"{'layers':<24}{'hidden':>7}{'bf16 eff 4k':>13}{'blockwise 4k':>16}{'tensorwise 4k':>16}"
          f"{'blockwise 16k':>16}{'FP8 kernels':>13}")
    for arch in ("q4b", "q32b", "l70b", "l405tp8", "dsv3", "q30"):
        m = "dense" if arch not in ("dsv3", "q30") else "moe16"
        b1, b4 = f"{arch}_{m}_b1", f"{arch}_{m}_b4"
        if b1 not in R:
            continue
        bw, tw, bw4 = f"{b1}_fp8blockwise", f"{b1}_fp8tensorwise", f"{b4}_fp8blockwise"
        # FP8 GEMMs are cuBLAS "qqtst" (quantised) kernels on H100; quantise / cast-transpose kernels count too.
        # Recomputed from the top kernels (the bench's own pattern missed "qqtst" before 2026-12-17).
        share = (sum(v for k, v in R[bw]["kernels_train"]["top_kernels"].items() if re.search(r"e4m3|e5m2|fp8|f8f8|float8|_f8_|qqtst|blk128|vec128|block_scaled|blockwise|qdq|quant|amax|cast_transpose", k, re.I))
                 / R[bw]["kernels_train"]["gpu_busy_ms"]) if bw in R else None
        pair = lambda x, y: f"{fmt(x)} / {fmt(y)}"  # noqa: E731
        print(f"{names[arch]:<24}{hidden[arch]:>7}{R[b1]['mfu_fwd']:>7.2f} / {R[b1]['mfu_train']:.2f}"
              f"{pair(sp(b1, bw, 'fwd_ms'), sp(b1, bw, 'train_ms')):>16}{pair(sp(b1, tw, 'fwd_ms'), sp(b1, tw, 'train_ms')):>16}"
              f"{pair(sp(b4, bw4, 'fwd_ms'), sp(b4, bw4, 'train_ms')):>16}{(f'{share:.0%}' if share is not None else '-'):>13}")
    print("\n'FP8 kernels' = share of the blockwise fwd+bwd GPU time in kernels named as FP8 / quantisation (0% would"
          " mean FP8 never engaged). 16k = 4 x 4k sequences per micro-batch.")


def cmd_summary(a):
    print(f"{'id':<12}{'E[R]':>6}{'meas s':>8}{'pred s':>8}{'ratio':>7}{'roll':>7}{'upd':>7}{'bc':>7}{'W/GPU':>7}")
    for c in sorted(DATA.glob("*/compare.json")):
        j = json.loads(c.read_text())
        m, p = j["measured"], j["predicted"]["now"]
        r = lambda k: m[k] / p[k] if p[k] else float("nan")  # noqa: E731
        w = (j.get("gpu") or {}).get("power_w_mean")
        print(f"{j['id']:<12}{j['er']:>6.0f}{m['t_step']:>8.0f}{p['t_step']:>8.0f}{r('t_step'):>7.2f}"
              f"{r('rollout'):>7.2f}{r('update'):>7.2f}{r('broadcast'):>7.2f}{(w or float('nan')):>7.0f}")
    print("ratio columns = measured / predicted (current model)")


# ---------------------------------------------------------------------------------------------------------
# archive: compact copy of finished runs for git
# ---------------------------------------------------------------------------------------------------------
KEEP = ["run.json", "timing.json", "env.txt", "overrides.txt", "recipe.yaml", "tags.txt", "compare.json",
        "lengths_meta.json"]


def cmd_archive(a):
    """runs/<id> -> data/<id> for every finished, compared run: small files as-is, metrics without the Ray GPU
    monitor series (the 1 Hz GPU log is summarised in compare.json), per-sample lengths gzipped. Plus the
    decode sweep results. Raw logs, rollout dumps and GPU traces stay in runs/."""
    if not RAW.is_dir():
        sys.exit(f"no {RAW}: nothing to archive")
    n = 0
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        if d.name.startswith("decode") or d.name in ("moe_bench", "moe_width", "fp8_width"):
            files = sorted(d.glob("*.json"))
            if files:
                (ARCHIVE / d.name).mkdir(parents=True, exist_ok=True)
                for f in files:
                    shutil.copy2(f, ARCHIVE / d.name / f.name)
                print(f"{d.name}: {len(files)} result files")
            continue
        if not ((d / "DONE").exists() and (d / "compare.json").exists()):
            continue                                     # failed or never compared: stays local
        out = ARCHIVE / d.name
        out.mkdir(parents=True, exist_ok=True)
        for k in KEEP:
            if (d / k).exists():
                shutil.copy2(d / k, out / k)
        m = [x for x in (d / "metrics.jsonl").read_text().splitlines() if x.strip() and '"tag": "ray/' not in x]
        (out / "metrics.jsonl").write_text("\n".join(m) + "\n")
        if (d / "lengths.jsonl").exists():
            (out / "lengths.jsonl.gz").write_bytes(gzip.compress((d / "lengths.jsonl").read_bytes(), mtime=0))
        n += 1
        print(f"{d.name}: archived")
    size = sum(f.stat().st_size for f in ARCHIVE.rglob("*") if f.is_file())
    print(f"{n} runs -> {ARCHIVE} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("plan"); s.add_argument("--price", type=float)
    s = sub.add_parser("predict"); s.add_argument("ids", nargs="*"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("compare"); s.add_argument("id")
    sub.add_parser("decode"); sub.add_parser("split"); sub.add_parser("summary"); sub.add_parser("archive")
    sub.add_parser("latency"); sub.add_parser("stages"); sub.add_parser("rollouts"); sub.add_parser("moebench"); sub.add_parser("moewidth"); sub.add_parser("fp8width")
    sub.add_parser("ceiling")
    a = ap.parse_args()
    {"plan": cmd_plan, "predict": cmd_predict, "compare": cmd_compare, "decode": cmd_decode, "latency": cmd_latency, "stages": cmd_stages, "rollouts": cmd_rollouts, "moebench": cmd_moebench, "moewidth": cmd_moewidth, "fp8width": cmd_fp8width,
     "ceiling": cmd_ceiling,
     "split": cmd_split, "summary": cmd_summary, "archive": cmd_archive}[a.cmd](a)
