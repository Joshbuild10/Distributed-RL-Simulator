"""Flatten every TensorBoard scalar under a run directory into metrics.jsonl ({tag, step, value} per line),
so the laptop needs no TensorBoard install. Also lists the tags, which is how the metric names are checked
after the first run.

    uv run python export_tb.py /workspace/runs/<id>
"""
import json
import sys
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

run_dir = Path(sys.argv[1])
files = sorted(f for f in run_dir.rglob("events.out.tfevents.*") if "attempt-" not in str(f))
if not files:
    sys.exit(f"no TensorBoard event files under {run_dir} (was logger.tensorboard_enabled on?)")
n, tags = 0, set()
with open(run_dir / "metrics.jsonl", "w") as out:
    for f in files:
        acc = EventAccumulator(str(f), size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags().get("scalars", []):
            tags.add(tag)
            for e in acc.Scalars(tag):
                out.write(json.dumps({"tag": tag, "step": e.step, "value": e.value, "wall": e.wall_time}) + "\n")
                n += 1
(run_dir / "tags.txt").write_text("\n".join(sorted(tags)) + "\n")
print(f"{n} scalars, {len(tags)} tags -> {run_dir/'metrics.jsonl'}  (tag list in tags.txt)")
