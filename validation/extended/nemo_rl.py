"""NeMo-RL GRPO performance-summary anchors (NVIDIA-NeMo/RL, docs/about/performance-summary.md).

Data (transcribed programmatically from the source; `python -m validation.extended.nemo_rl --check-sources` re-downloads
and diffs every field):
  sources/nemo_rl_perf_summary.csv  every row of the perf tables at v0.8.0 (released 2026-11-06), v0.6.0
                                    (2026-04-30; the v0.7.0 docs carry the same v0.6 table) and v0.5.0 (2026-01-31),
                                    verbatim, plus our `recipe` column naming the recipe YAML behind the row.
  sources/nemo_rl_recipes.csv       fields resolved from those recipe YAMLs (examples/configs/recipes/llm/performance
                                    at the same tag, through `defaults:` inheritance from examples/configs/grpo_math_1B.yaml).

Mapping a row to a Scenario (each choice is listed, with its evidence, in validation/REPORT.md (audit box)):
  * E[R] = 'G-Average Seq len', the mean GENERATED length ('G-' = generation-related). On every on-policy row
    the table's Tokens/sec/GPU equals G-GBS * (prompt + G-avg) / (step * GPUs) with a constant ~100-130-token
    prompt, which only works if G-avg excludes the prompt. prompt_len = PROMPT_LEN, the median implied by those rows.
  * GPUs, gen/train split, P x G, T-GBS, max length, vLLM TP*PP, activation checkpointing, FP8 gen/train and
    max trajectory age come from the recipe; on-policy rows are colocated (train and generate on the same GPUs).
  * opt_steps = G-GBS / T-GBS; recomp_old = 1 stands in for the reference-policy forward (KL penalty 0.01 in
    every recipe); async rows: k_broadcast = 1, k_rollout = max trajectory age (so policy_age = age).
  * MFU 0.40 train / 0.30 inference (the paper defaults), bw_eff 0.85, response-length cv 0.35 (assumed: only
    E[R^2] for attention reads), 400 GB/s in-cluster weight broadcast.
Not modelled: Nemotron-3-Super-120B-A12B rows (hybrid Mamba-2/attention latent-MoE, HF model_type nemotron_h;
the model has no SSM layers).

Default comparison set: off-policy rows only (async, separate generation GPUs). On-policy rows are colocated
(refit + offload/onload between phases, not modelled) and are reported separately (author decision 2026-12-08).
"""
from __future__ import annotations

import csv
import statistics as st
from dataclasses import replace
from pathlib import Path

import model
from specs import Scenario, RLSpec, AlgoSpec, HWSpec, NetSpec, VerifySpec
from feasibility.models import MODELS
from feasibility.hardware import node_hw
from validation.presets import QWQ32B
from validation.extended.moe_decode import patched

SRC = Path(__file__).with_name("sources")
BASE_URL = "https://raw.githubusercontent.com/NVIDIA-NeMo/RL"
RELEASE = "v0.8.0"

# Qwen3-32B (HF config: 64 layers, d 5120, 64 q / 8 kv heads x 128, vocab 151,936, untied; 32.8B total, 31.2B non-embedding)
QWEN3_32B = replace(QWQ32B, name="Qwen3-32B (dense)", p_total=32.8e9, p_active=31.2e9, n_q_heads=64, vocab=151936)
MODEL = {"DeepSeek V3": MODELS["DeepSeek-V3"], "Qwen3-235B-A22B": MODELS["Qwen3-235B-A22B"],
         "Qwen3-30B-A3B": MODELS["Qwen3-30B-A3B"], "Qwen3-32B": QWEN3_32B, "LLAMA3.1_8B": MODELS["Llama3-8B"]}
ALIASES = {"Qwen3-30B3A": "Qwen3-30B-A3B", "Qwen3-235B": "Qwen3-235B-A22B"}   # renamed between releases

MFU_TRAIN, MFU_INF, BW_EFF, CV = 0.40, 0.30, 0.85, 0.35

_NUM = {"t_max_seq", "g_avg_seq_len", "gpus", "g_gbs", "t_gbs", "tok_s_gpu", "step_s", "cluster_nodes", "gpus_per_node",
        "gen_colocated", "gen_gpus", "prompts_per_step", "gens_per_prompt", "train_gbs", "max_total_seq", "vllm_tp",
        "vllm_pp", "act_ckpt", "train_fp8", "async_grpo", "max_age", "in_flight_updates", "kl_penalty"}


def _read(name):
    with open(SRC / name, newline="", encoding="utf-8") as fh:
        return [{k: (float(v) if k in _NUM and v != "" else v) for k, v in r.items()} for r in csv.DictReader(fh)]


PERF = _read("nemo_rl_perf_summary.csv")
RECIPES = {(r["release"], r["recipe"]): r for r in _read("nemo_rl_recipes.csv")}


def implied_prompt_len(row) -> float:
    """Prompt tokens per sample implied by an on-policy row: tok/s/GPU * step * GPUs / G-GBS - G-avg."""
    return row["tok_s_gpu"] * row["step_s"] * row["gpus"] / row["g_gbs"] - row["g_avg_seq_len"]


PROMPT_LEN = round(st.median(implied_prompt_len(r) for r in PERF
                             if r["release"] == RELEASE and r["policy"] == "On policy"))


def rows(release=RELEASE, modelled_only=True):
    """(perf row, recipe) pairs for a release; modelled_only drops rows with no recipe or no ModelSpec."""
    out = []
    for r in PERF:
        if r["release"] != release or r["algorithm"] != "GRPO":
            continue
        rec = RECIPES.get((release, r["recipe"]))
        if modelled_only and (rec is None or r["model"] not in MODEL):
            continue
        out.append((r, rec))
    return out


def scenario(row, rec, mfu_train=MFU_TRAIN, mfu_inf=MFU_INF, cv=CV, bw_eff=BW_EFF) -> Scenario:
    gpu = "GB200" if row["table"].startswith("GB200") else "H100"
    gpn = int(rec["gpus_per_node"])
    coloc = bool(rec["gen_colocated"])
    n_tr = int(row["gpus"]) if coloc else int(row["gpus"] - rec["gen_gpus"])
    n_in = int(row["gpus"]) if coloc else int(rec["gen_gpus"])
    eng = int(rec["vllm_tp"] * rec["vllm_pp"])          # one inference "node" = one vLLM engine
    fp8_gen = rec["gen_precision"] == "fp8"
    P, G = int(rec["prompts_per_step"]), int(rec["gens_per_prompt"])
    asy = bool(rec["async_grpo"])
    return Scenario(
        name=f"NeMo-RL {row['release']} {rec['recipe']}", model=MODEL[row["model"]],
        rl=RLSpec(P, G, PROMPT_LEN, float(row["g_avg_seq_len"]), cv, int(row["t_max_seq"]) - PROMPT_LEN,
                  oversample_override=1.0),
        algo=AlgoSpec(recomp_act=int(rec["act_ckpt"]), recomp_old=1, opt_steps=max(1, P * G // int(rec["train_gbs"])),
                      seqs_per_micro_per_gpu=1.0, b_weights_inf=1.0 if fp8_gen else 2.0,
                      tput_mult_inf=2.0 if fp8_gen else 1.0, tput_mult_train=2.0 if rec["train_fp8"] else 1.0,
                      k_broadcast=1 if asy else 0, k_rollout=max(1, int(rec["max_age"])) if asy else 1),
        train_hw=HWSpec("train", n_nodes=n_tr // gpn, gpus_per_node=gpn, mfu=mfu_train, penalty_para=1.0,
                        n_shard=n_tr, **node_hw(gpu, gpn)),
        inf_hw=HWSpec("inf", n_nodes=n_in // eng, gpus_per_node=eng, mfu=mfu_inf, bw_eff=bw_eff, **node_hw(gpu, eng)),
        net=NetSpec(bandwidth=400e9, latency=0.01),
        verify=VerifySpec(mode="rule", seconds_per_rollout=0.01, n_verifier_workers=1024),
        notes="", published={"t_step": float(row["step_s"])})


def predict(row, rec, moe_fix=True, tail=False, tail_frac=1.0, **kw):
    """Model step time (s) and the binding stage.

    moe_fix: expert-touch decode read (validation/extended/moe_decode.py).
    tail:    OFF by default; diagnostic only, not part of the validation. It stretches the age-1 rollout as if
             each batch ran to the length cap (tail_frac=1) with nothing else on the engines. NeMo-RL v0.8.0's
             collector (async_utils/trajectory_collector.py) does start batches as cohorts: at weight version w
             it may only start prompts for batch w+1 (_calculate_target_weights) and then pauses until the next
             weight update (_should_pause_for_generation_limits), so each batch finishes at its longest
             response. But with in-flight weight updates (on in every async recipe) batch w+1 starts as soon as
             weights w land, while batch w is still draining, so two cohorts overlap and the step period is
             ~max((D + U + refit)/2, U + refit, mean-length rollout), not D. Re-scored that way the tail adds
             almost nothing (MoE median -49% vs -50% without it), so this multiplier overstates the effect by
             up to ~2x (e.g. +33% on the single-wave H100 Qwen3-235B row)."""
    sc = scenario(row, rec, **kw)
    with patched(moe_fix):
        r = model.simulate(sc)
    roll = r.ro.t_rollout
    if tail and int(rec["max_age"]) <= 1:
        f = 1.0 + tail_frac * (sc.rl.max_response_len / sc.rl.response_len_mean - 1.0) / max(1.0, r.ro.n_waves)
        roll *= f
    stages = {"rollout": roll + r.t_verify, "update": r.t_update, "broadcast": r.t_bc}
    t = max(stages.values()) if sc.algo.k_broadcast >= 1 else sum(stages.values())
    return t, max(stages, key=stages.get), r


def mc(row, rec, n=300, seed=0):
    """90 % interval of the +fix prediction over the unpublished inputs, with the same priors as
    validation/uncertainty.py where they overlap -- trainer MFU ~ Tri(0.6*mode, mode, 0.5), inference MFU
    ~ U(0.10, 0.40) -- plus the inputs that bind the decode-bound MoE rows: HBM bandwidth efficiency
    ~ U(0.6, 0.9) and response-length cv ~ U(0.2, 0.6). E[R] is published (G-avg) and pinned.
    Returns (p5, p50, p95)."""
    import random
    from validation.uncertainty import MFU_INF_RANGE
    rng = random.Random(f"{_key(row)}|{seed}")
    out = sorted(predict(row, rec, mfu_train=rng.triangular(0.6 * MFU_TRAIN, 0.5, MFU_TRAIN),
                         mfu_inf=rng.uniform(*MFU_INF_RANGE), cv=rng.uniform(0.2, 0.6),
                         bw_eff=rng.uniform(0.6, 0.9))[0] for _ in range(n))
    return out[n // 20], out[n // 2], out[-(n // 20) - 1]


def offpolicy(release=RELEASE, with_mc=True):
    """The scored set: async (off-policy) GRPO rows, +fix point (no length tail) and (optionally) the MC interval."""
    out = []
    for r, rec in rows(release):
        if not rec["async_grpo"]:
            continue
        d = dict(row=r, pred=predict(r, rec)[0], pub=r["step_s"], moe=MODEL[r["model"]].is_moe,
                 stale=(r["table"], r["model"], r["policy"], int(r["gpus"])) in STALE)
        if with_mc:
            d["lo"], d["p50"], d["hi"] = mc(r, rec)
        out.append(d)
    return out


def label(r):
    return f"{r['table']} {r['model']} {r['policy'].replace('-step Off', '-off')} {int(r['gpus'])} GPUs"


def _key(r):
    return (r["algorithm"], r["table"], ALIASES.get(r["model"], r["model"]), r["policy"], int(r["gpus"]), int(r["t_max_seq"]))


def version_drift():
    """Same table/model/policy/GPUs/length and same parallelism in an older release -> step-time ratio new/old."""
    old = {}
    for r in PERF:
        if r["release"] != RELEASE:
            old.setdefault(_key(r), {})[r["release"]] = r
    out = []
    for r in PERF:
        if r["release"] != RELEASE or _key(r) not in old:
            continue
        for rel, o in sorted(old[_key(r)].items()):
            same = (o["gen_tp_pp"], o["train_par"], o["g_gbs"], o["t_gbs"]) == (r["gen_tp_pp"], r["train_par"], r["g_gbs"], r["t_gbs"])
            out.append((r, rel, o, same))
    return out


def _label(r):
    return f"{r['table']:11s} {r['model'][:15]:15s} {r['policy'][:10]:10s} {int(r['gpus']):4d}"


# Rows whose published time is not comparable with the rest of v0.8 (v0.8 76.1 s vs v0.5 67.6 / v0.6 59.2 s: slower while every other row got faster):
#   H100 FP8 DeepSeek-V3 1-off: 67.6 -> 59.2 -> 76.1 s over v0.5/v0.6/v0.8 while the BF16 twin went 64.9 -> 64.1 -> 24.0 s;
#   it missed the v0.8 speed-ups, so it measures older software, not FP8.
STALE = {("H100 FP8", "DeepSeek V3", "1-step Off", 512)}


def report(release=RELEASE):
    print(f"NeMo-RL {release} GRPO perf summary vs model (MFU {MFU_TRAIN}/{MFU_INF}, bw_eff {BW_EFF}, "
          f"prompt {PROMPT_LEN} tok implied by on-policy tok/s, E[R] = G-avg)")
    print(f"{'row':45s}{'pub s':>8s}{'as-is':>8s}{'+fix':>8s}{'+tail*':>8s}  binds    err(as-is/+fix/+tail*)   (*diagnostic upper bound, not scored)")
    res = []
    for r, rec in rows(release):
        a, _, _ = predict(r, rec, moe_fix=False, tail=False)
        b, _, _ = predict(r, rec, moe_fix=True, tail=False)
        c, bind, _ = predict(r, rec, moe_fix=True, tail=True)
        pub = r["step_s"]
        e = [(x - pub) / pub * 100 for x in (a, b, c)]
        res.append((r, rec, e))
        flag = " stale" if (r["table"], r["model"], r["policy"], int(r["gpus"])) in STALE else ""
        print(f"{_label(r):45s}{pub:8.1f}{a:8.1f}{b:8.1f}{c:8.1f}  {bind:8s} {e[0]:+5.0f} {e[1]:+5.0f} {e[2]:+5.0f}{flag}")
    off = [x for x in res if x[1]["async_grpo"]]
    print("\nSummary, off-policy rows (default set; on-policy colocated rows above are excluded):")
    subsets = [
        ("dense", lambda r: not MODEL[r["model"]].is_moe),
        ("MoE", lambda r: MODEL[r["model"]].is_moe),
        ("MoE excl. stale FP8 row", lambda r: MODEL[r["model"]].is_moe and (r["table"], r["model"], r["policy"], int(r["gpus"])) not in STALE),
    ]
    for lab, f in subsets:
        sel = [e for r, rec, e in off if f(r)]
        if sel:
            cells = "  ".join(f"{n} {st.median(x[i] for x in sel):+4.0f}% [{min(x[i] for x in sel):+.0f}..{max(x[i] for x in sel):+.0f}]"
                              for i, n in enumerate(("as-is", "+fix", "+fix+tail*")))
            print(f"  {lab:26s} n={len(sel):2d}  {cells}")
    return res


def drift_report():
    print(f"\nRelease drift at fixed config (step time {RELEASE} / older; same parallelism and batch unless marked):")
    for r, rel, o, same in version_drift():
        print(f"  {_label(r):45s} {rel}: {o['step_s']:7.1f} s -> {r['step_s']:7.1f} s  x{r['step_s'] / o['step_s']:.2f}"
              f"{'' if same else '  (config changed)'}")


# ------------------------------------------------------------------ source re-check (network)
def _parse_perf_md(text):
    import re
    out, section = [], None
    for line in text.splitlines():
        m = re.match(r"^### (.+?) Benchmarks", line)
        if m:
            section = m.group(1).strip()
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if line.startswith("|") and c[0] in ("GRPO", "DAPO", "PPO"):
            out.append(dict(table=section, algorithm=c[0], model=c[1], policy=c[2], t_max_seq=c[3], g_avg_seq_len=c[4], gpus=c[5],
                            g_gbs=c[6], t_gbs=c[7], gen_tp_pp=c[8], train_par=c[9], tok_s_gpu=c[10], step_s=c[11]))
    return out


def check_sources(releases=("v0.8.0", "v0.6.0", "v0.5.0")):
    """Re-download the perf tables and every recipe in sources/, re-derive the fields, and diff them."""
    import copy, re, urllib.request, yaml

    def fetch(url):
        with urllib.request.urlopen(url, timeout=60) as resp:
            return resp.read().decode("utf-8")

    def num(s):
        return float(str(s).replace(",", ""))

    bad = 0
    for rel in releases:
        src = _parse_perf_md(fetch(f"{BASE_URL}/{rel}/docs/about/performance-summary.md"))
        mine = [r for r in PERF if r["release"] == rel]
        if len(src) != len(mine):
            print(f"{rel}: row count {len(mine)} in CSV vs {len(src)} in source"); bad += 1
        for s, m in zip(src, mine):
            for k in ("table", "algorithm", "model", "policy", "gen_tp_pp", "train_par"):
                if s[k] != m[k]:
                    print(f"{rel} {_label(m)} {k}: CSV {m[k]!r} vs source {s[k]!r}"); bad += 1
            for k in ("t_max_seq", "g_avg_seq_len", "gpus", "g_gbs", "t_gbs", "tok_s_gpu", "step_s"):
                if abs(num(s[k]) - m[k]) > 1e-9:
                    print(f"{rel} {_label(m)} {k}: CSV {m[k]} vs source {s[k]}"); bad += 1

    def merge(a, b):
        o = copy.deepcopy(a)
        for k, v in (b or {}).items():
            o[k] = merge(o[k], v) if isinstance(v, dict) and isinstance(o.get(k), dict) else copy.deepcopy(v)
        return o

    def load(rel, path, cache):
        if path not in cache:
            cache[path] = yaml.safe_load(fetch(f"{BASE_URL}/{rel}/{path}")) or {}
        d = copy.deepcopy(cache[path])
        parent = d.pop("defaults", None)
        if parent:
            base = str(Path(path).parent / parent).replace("\\", "/")
            parts = []
            for p in base.split("/"):
                parts.pop() if p == ".." else (parts.append(p) if p != "." else None)
            d = merge(load(rel, "/".join(parts), cache), d)
        return d

    def get(root, path, default=None):
        d = root
        for k in path.split("."):
            if not isinstance(d, dict) or k not in d:
                return default
            d = d[k]
        if isinstance(d, str):
            m = re.fullmatch(r"\$\{([^}]+)\}", d.strip())
            if m:
                return get(root, m.group(1), default)
        return d

    cache = {}
    for (rel, name), rec in RECIPES.items():
        c = load(rel, f"examples/configs/recipes/llm/performance/{name}", cache)
        asy = bool(get(c, "grpo.async_grpo.enabled", False))
        co = bool(get(c, "policy.generation.colocated.enabled"))
        got = dict(cluster_nodes=get(c, "cluster.num_nodes"), gpus_per_node=get(c, "cluster.gpus_per_node"),
                   gen_colocated=int(co), gen_gpus=0 if co else get(c, "policy.generation.colocated.resources.num_nodes")
                   * get(c, "policy.generation.colocated.resources.gpus_per_node"),
                   prompts_per_step=get(c, "grpo.num_prompts_per_step"), gens_per_prompt=get(c, "grpo.num_generations_per_prompt"),
                   train_gbs=get(c, "policy.train_global_batch_size"), max_total_seq=get(c, "policy.max_total_sequence_length"),
                   vllm_tp=get(c, "policy.generation.vllm_cfg.tensor_parallel_size"),
                   vllm_pp=get(c, "policy.generation.vllm_cfg.pipeline_parallel_size", 1) or 1,
                   act_ckpt=int(bool(get(c, "policy.megatron_cfg.activation_checkpointing"))),
                   train_fp8=int(bool(get(c, "policy.megatron_cfg.fp8_cfg.enabled", False))), async_grpo=int(asy),
                   max_age=get(c, "grpo.async_grpo.max_trajectory_age_steps") if asy else 0,
                   kl_penalty=get(c, "loss_fn.reference_policy_kl_penalty"))
        for k, v in got.items():
            if abs(float(v) - float(rec[k])) > 1e-9:
                print(f"{rel} {name} {k}: CSV {rec[k]} vs recipe {v}"); bad += 1
        if get(c, "policy.generation.vllm_cfg.precision") != rec["gen_precision"]:
            print(f"{rel} {name} gen_precision mismatch"); bad += 1
    print(f"check_sources: {bad} mismatches ({sum(len([r for r in PERF if r['release'] == x]) for x in releases)} "
          f"table rows, {len(RECIPES)} recipes)")
    return bad


if __name__ == "__main__":
    import sys
    if "--check-sources" in sys.argv:
        sys.exit(1 if check_sources() else 0)
    report()
    drift_report()
