#!/usr/bin/env bash
# Bundle results for the laptop: everything under /workspace/runs EXCEPT NeMo's raw per-step rollout dumps
# (train_data_step*.jsonl: text + token ids, large; lengths.jsonl holds what analyse.py needs) and moved-aside
# failed attempts. The raw dumps stay on the volume.
# Interrupted runs (Ctrl-C, time limit, pod stopped mid-run) never reached run_rl.sh's export step, so first
# (re-)export every run whose metrics.jsonl is missing or older than its TensorBoard events. Safe to run while
# a run is still going (it packs a snapshot).
set -uo pipefail
source /workspace/runpod.env
for d in /workspace/runs/*/; do
  d=${d%/}
  [ -d "$d/logs" ] || continue
  if [ ! -f "$d/metrics.jsonl" ] || [ -n "$(find "$d/logs" -name 'events.out.tfevents.*' -newer "$d/metrics.jsonl" -print -quit)" ]; then
    echo "[pack] exporting $(basename "$d")"
    (cd "$NEMO_DIR" && uv run python "$RUNPOD_DIR/pod/export_tb.py" "$d") || true
    python3 "$RUNPOD_DIR/pod/extract_lengths.py" "$d" || true
  fi
done
tar czf /workspace/results.tgz.tmp -C /workspace --exclude='train_data_step*.jsonl' --exclude='attempt-*' runs \
  && mv /workspace/results.tgz.tmp /workspace/results.tgz
echo "packed $(du -h /workspace/results.tgz | cut -f1) -> /workspace/results.tgz"
