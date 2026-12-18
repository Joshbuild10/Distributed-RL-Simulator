"""Turn a run from runs.py into NeMo-RL command-line overrides, checked against the actual recipe YAML.

NeMo-RL config key names move between releases, so nothing is trusted blind: the recipe is loaded with its
`defaults:` chain, flattened, and every knob is matched to a key that really exists. A knob whose key is
missing stops the launch with the nearest candidates printed, instead of failing 10 minutes into a run.

    uv run python nemo_cfg.py keys  --recipe grpo-qwen3-30ba3b-4n8g-async-1off.yaml   # dump every key
    uv run python nemo_cfg.py emit  --run d8b --log-dir /workspace/runs/d8b            # one override per line
Run from the NeMo-RL checkout (NEMO_DIR) so its environment provides PyYAML.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import runs  # noqa: E402

NEMO_DIR = Path(os.environ.get("NEMO_DIR", ".")).resolve()

# knob -> preferred dotted key. If that key is absent, the knob's LEAF name is searched for and used when it
# matches exactly one key (a warning is printed); otherwise the launch stops.
KNOBS = {
    "model":       "policy.model_name",
    "nodes":       "cluster.num_nodes",
    "gpn":         "cluster.gpus_per_node",
    "prompts":     "grpo.num_prompts_per_step",
    "gens":        "grpo.num_generations_per_prompt",
    "steps":       "grpo.max_num_steps",
    "max_seq":     "policy.max_total_sequence_length",
    "train_gbs":   "policy.train_global_batch_size",
    "colocated":   "policy.generation.colocated.enabled",
    "gen_gpn":     "policy.generation.colocated.resources.gpus_per_node",
    "gen_nodes":   "policy.generation.colocated.resources.num_nodes",
    "gen_tp":      "policy.generation.vllm_cfg.tensor_parallel_size",
    "gen_prec":    "policy.generation.vllm_cfg.precision",
    "gen_kv":      "policy.generation.vllm_cfg.kv_cache_dtype",
    "train_fp8":   "policy.megatron_cfg.fp8_cfg.enabled",
    "train_fp8_fmt":    "policy.megatron_cfg.fp8_cfg.fp8",
    "train_fp8_recipe": "policy.megatron_cfg.fp8_cfg.fp8_recipe",
    "train_fp8_param":  "policy.megatron_cfg.fp8_cfg.fp8_param",
    "async":       "grpo.async_grpo.enabled",
    "max_age":     "grpo.async_grpo.max_trajectory_age_steps",
    "in_flight":   "grpo.async_grpo.in_flight_weight_updates",
    "async_eng":   "policy.generation.vllm_cfg.async_engine",
    "is_corr":     "loss_fn.use_importance_sampling_correction",
    "train_tp":    "policy.megatron_cfg.tensor_model_parallel_size",
    "train_pp":    "policy.megatron_cfg.pipeline_model_parallel_size",
    "train_ep":    "policy.megatron_cfg.expert_model_parallel_size",
    "act_ckpt":    "policy.megatron_cfg.activation_checkpointing",
    "act_ckpt_am": "policy.automodel_cfg.activation_checkpointing",   # same knob, DTensor/Automodel trainer
    "train_mb":    "policy.train_micro_batch_size",                  # quickstart: logprob batch follows it
    "logprob_mb":  "policy.logprob_batch_size",
    "seq_par":     "policy.megatron_cfg.sequence_parallel",
    "val_period":  "grpo.val_period",
    "val_start":   "grpo.val_at_start",
    "ckpt":        "checkpointing.enabled",
    "log_dir":     "logger.log_dir",
    "tb":          "logger.tensorboard_enabled",
    "wandb":       "logger.wandb_enabled",
    "wandb_name":  "logger.wandb.name",
    "wandb_proj":  "logger.wandb.project",
}


def find_recipe(name: str) -> Path:
    hits = sorted((NEMO_DIR / "examples" / "configs").rglob(name))
    if not hits:
        sys.exit(f"recipe {name} not found under {NEMO_DIR}/examples/configs (is NEMO_DIR right? release changed?)")
    return hits[0]


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load(path: Path) -> dict:
    """Recipe with its `defaults:` parents merged underneath (child wins)."""
    cfg = yaml.safe_load(path.read_text()) or {}
    parents = cfg.pop("defaults", None)
    if parents is None:
        return cfg
    base = {}
    for p in parents if isinstance(parents, list) else [parents]:
        cand = [path.parent / p, NEMO_DIR / p, NEMO_DIR / "examples" / "configs" / Path(p).name]
        hit = next((c for c in cand if c.is_file()), None) or (find_recipe(Path(p).name) if p else None)
        base = _merge(base, load(hit))
    return _merge(base, cfg)


def flatten(d: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{pre}.{k}" if pre else str(k)
        if isinstance(v, dict) and v:
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def resolve(flat: dict, knob: str) -> str:
    want = KNOBS[knob]
    if want in flat:
        return want
    leaf = want.rsplit(".", 1)[-1]
    hits = [k for k in flat if k.rsplit(".", 1)[-1] == leaf]
    if len(hits) == 1:
        print(f"[nemo_cfg] WARNING knob {knob}: {want} absent, using {hits[0]}", file=sys.stderr)
        return hits[0]
    near = [k for k in flat if leaf.split("_")[0] in k][:12]
    sys.exit(f"[nemo_cfg] knob {knob}: key {want} not in recipe ({len(hits)} leaf matches). "
             f"Edit KNOBS in nemo_cfg.py. Nearby keys:\n  " + "\n  ".join(hits or near))


def fmt(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def overrides(run: runs.Run, log_dir: str) -> list[str]:
    flat = flatten(load(find_recipe(run.recipe)))
    want = {"model": run.model, "nodes": run.nodes, "gpn": run.gpn, "steps": run.steps,
            "val_period": 0, "val_start": False, "ckpt": False,
            "log_dir": log_dir, "tb": True, "wandb": bool(os.environ.get("WANDB_API_KEY")),
            "prompts": run.prompts, "gens": run.gens, "train_gbs": run.train_gbs, "max_seq": run.max_seq,
            "gen_tp": run.gen_tp, "gen_prec": run.gen_precision, "train_tp": run.train_tp, "train_pp": run.train_pp, "train_ep": run.train_ep,
            "act_ckpt": run.act_ckpt, "train_mb": run.train_mb, "logprob_mb": run.logprob_mb,
            # Megatron refuses sequence parallelism without tensor parallelism (the dense recipe turns it on)
            "seq_par": None if run.train_tp is None else run.train_tp > 1,
            "gen_kv": run.kv_dtype}
    if run.train_precision == "fp8":     # NeMo's H100 FP8 training recipe (DeepSeek-V3 FP8 async)
        want.update(train_fp8=True, train_fp8_fmt="e4m3", train_fp8_recipe="blockwise", train_fp8_param=False)
    # The quickstart config trains with the Automodel (DTensor) backend, not Megatron: route checkpointing there
    if flat.get("policy.automodel_cfg.enabled") and want["act_ckpt"] is not None:
        want["act_ckpt_am"] = want.pop("act_ckpt")
    if want["wandb"]:
        want.update(wandb_name=run.id, wandb_proj="drl-runpod")
    if run.colocated:
        want["colocated"] = True
    else:
        # Async GRPO as the NeMo async recipes run it (they set these; the quickstart config used by e0b doesn't)
        if run.sync:   # separate generation GPUs, but generate-then-train (needed for NeMo's FP8 KV cache)
            want.update(colocated=False, **{"async": False}, in_flight=False, async_eng=False, is_corr=True)
        else:
            want.update(colocated=False, **{"async": True}, max_age=run.max_age, in_flight=True, async_eng=True,
                        is_corr=True)
        # Generation GPUs: whole nodes when they span nodes, else a slice of the one node
        if run.gen_gpus >= run.gpn:
            assert run.gen_gpus % run.gpn == 0, "multi-node generation must be whole nodes"
            want.update(gen_nodes=run.gen_gpus // run.gpn, gen_gpn=run.gpn)
        else:
            assert run.nodes == 1, "a partial-node generation pool is only set up for single-node runs"
            want.update(gen_nodes=None, gen_gpn=run.gen_gpus)
    out = []
    for knob, v in want.items():
        if v is None and knob not in ("gen_nodes",):
            continue                                  # None = keep the recipe's value
        out.append(f"{resolve(flat, knob)}={fmt(v)}")
    # The perf recipes refit over NCCL reshard, which refuses an FP8 vLLM unless the trainer keeps FP8 params
    # (fp8_param=True, i.e. FP8 training). Fall back to the default collective refit (quantised on load in vLLM),
    # the path the quickstart FP8 run used. timing/train/weight_sync is logged, so the transport change can be
    # separated from the FP8 decode speed-up when comparing with the bf16 twin.
    if run.gen_precision == "fp8" and flat.get("policy.generation.refit_transport") == "nccl_reshard":
        out.append("policy.generation.refit_transport=null")
    out += list(run.extra)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["keys", "emit", "path"])
    ap.add_argument("--recipe")
    ap.add_argument("--run")
    ap.add_argument("--log-dir", default="")
    a = ap.parse_args()
    if a.cmd == "keys":
        for k, v in sorted(flatten(load(find_recipe(a.recipe or runs.get(a.run).recipe))).items()):
            print(f"{k} = {v}")
    elif a.cmd == "path":
        print(find_recipe(runs.get(a.run).recipe))
    else:
        print("\n".join(overrides(runs.get(a.run), a.log_dir)))
