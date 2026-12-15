"""Per-sample prompt/generated lengths from NeMo-RL's per-step rollout dumps (train_data_step<N>.jsonl).

Reduces the dumps (text + token ids, can be hundreds of MB) to runs/<id>/lengths.jsonl, one small row per
trained sample, which analyse.py turns into E[R], cv, quantiles and the censored fraction. Stdlib only:
runs on the pod (run_rl.sh calls it) or on the laptop against copied logs.

    python extract_lengths.py /workspace/runs/<id>

Field names are not documented, so each length is taken from the first source that exists, and the method
used is recorded in lengths_meta.json:
  generated: an explicit length field, else sum(token_loss_mask) (1 on the policy's own tokens),
             else len(token_ids) - prompt length
  prompt:    an explicit prompt-length field, else total length (input_lengths / len(token_ids)) - generated
"""
import json
import re
import sys
from pathlib import Path

GEN_KEYS = ("generation_lengths", "gen_lengths", "response_lengths", "num_generated_tokens", "generation_length")
PROMPT_KEYS = ("prompt_lengths", "prompt_length", "num_prompt_tokens")
TOTAL_KEYS = ("input_lengths", "total_lengths", "sequence_lengths", "length")


def _num(v):
    if isinstance(v, list):                    # batched dict rows sometimes keep a 1-element list
        v = v[0] if len(v) == 1 and not isinstance(v[0], list) else None
    return float(v) if isinstance(v, (int, float)) else None


def _flat(v):
    while isinstance(v, list) and v and isinstance(v[0], list):
        v = [x for sub in v for x in sub]
    return v if isinstance(v, list) else None


def sample(row):
    """(prompt, generated, reward, gen_method, prompt_method) or None."""
    gen = gm = None
    for k in GEN_KEYS:
        if k in row and _num(row[k]) is not None:
            gen, gm = _num(row[k]), k
            break
    if gen is None and _flat(row.get("token_loss_mask")) is not None:
        gen, gm = float(sum(_flat(row["token_loss_mask"]))), "sum(token_loss_mask)"
    total = tm = None
    for k in TOTAL_KEYS:
        if k in row and _num(row[k]) is not None:
            total, tm = _num(row[k]), k
            break
    if total is None and _flat(row.get("token_ids")) is not None:
        total, tm = float(len(_flat(row["token_ids"]))), "len(token_ids)"
    prompt = pm = None
    for k in PROMPT_KEYS:
        if k in row and _num(row[k]) is not None:
            prompt, pm = _num(row[k]), k
            break
    if gen is None and prompt is not None and total is not None:
        gen, gm = total - prompt, f"{tm} - {pm}"
    if prompt is None and gen is not None and total is not None and total >= gen:
        prompt, pm = total - gen, f"{tm} - generated"
    if gen is None:
        return None
    reward = next((_num(row[k]) for k in ("rewards", "reward", "total_reward") if k in row), None)
    return prompt, gen, reward, gm, pm


def main(run_dir: Path):
    files = sorted((f for f in run_dir.rglob("train_data_step*.jsonl") if "attempt-" not in str(f)),
                   key=lambda p: int(re.search(r"step(\d+)", p.name).group(1)))
    if not files:
        print(f"[lengths] no train_data_step*.jsonl under {run_dir}: per-sample lengths unavailable "
              f"(compare falls back to the TensorBoard mean and the cv prior)")
        return 1
    n = skipped = 0
    methods, keys = set(), set()
    with open(run_dir / "lengths.jsonl", "w") as out:
        for f in files:
            step = int(re.search(r"step(\d+)", f.name).group(1))
            with open(f) as fh:
                for line in fh:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    keys.update(row)
                    s = sample(row)
                    if s is None:
                        skipped += 1
                        continue
                    p, g, r, gm, pm = s
                    methods.add((gm, pm))
                    out.write(json.dumps({"step": step, "prompt": p, "gen": g, "reward": r}) + "\n")
                    n += 1
    meta = dict(files=len(files), samples=n, skipped=skipped, methods=sorted(map(list, methods)),
                keys=sorted(keys))
    (run_dir / "lengths_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[lengths] {n} samples from {len(files)} steps ({skipped} rows without a length) via {sorted(methods)}")
    if not n:
        print(f"[lengths] row keys seen: {sorted(keys)}  -> extend GEN_KEYS/TOTAL_KEYS in extract_lengths.py")
    return 0 if n else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
