#!/usr/bin/env bash
# Run several registered runs back to back, unattended. Finished runs are skipped, a failure does not stop
# the queue. AUTO_STOP=1 stops the pod at the end (needs runpodctl in the image), so GPUs never sit idle.
#   bash queue.sh d4b d8b d14b s4b-g2 s4b-g6 s4b-g7 l8b
set -uo pipefail
source /workspace/runpod.env
for id in "$@"; do
  bash "$RUNPOD_DIR/pod/run_rl.sh" "$id"
done
echo "== queue summary"
for id in "$@"; do
  d=/workspace/runs/$id
  s=$( [ -f "$d/DONE" ] && echo DONE || ([ -f "$d/FAILED" ] && echo FAILED || echo "not run") )
  w=$(python3 -c "import json;print(round(json.load(open('$d/timing.json'))['wall_s']/60))" 2>/dev/null || echo "?")
  echo "  $id  $s  ${w} min"
done
if [ "${AUTO_STOP:-0}" = 1 ]; then bash "$RUNPOD_DIR/pod/pack.sh"; bash "$RUNPOD_DIR/pod/stop_pod.sh"; fi
