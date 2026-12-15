#!/usr/bin/env bash
# Stop this pod (GPU billing ends; the network volume keeps everything). Needs runpodctl and the pod's own
# RUNPOD_API_KEY / RUNPOD_POD_ID, which RunPod puts in the container environment (imported here because SSH
# shells don't inherit it).
# overnight.sh holds this file while its queue runs, so an earlier chained stop can't kill the queue
if [ -e /workspace/runpod/NO_STOP ]; then echo "[stop_pod] $(date -Is) NOT stopped: $(cat /workspace/runpod/NO_STOP)"; exit 0; fi
eval "$(tr "\0" "\n" < /proc/1/environ 2>/dev/null | grep -E "^(RUNPOD_POD_ID|RUNPOD_API_KEY)=" | sed "s/^/export /")"
if ! command -v runpodctl >/dev/null; then echo "[stop_pod] runpodctl not installed: pod NOT stopped"; exit 1; fi
if [ -z "${RUNPOD_POD_ID:-}" ]; then echo "[stop_pod] RUNPOD_POD_ID unknown: pod NOT stopped"; exit 1; fi
echo "[stop_pod] $(date -Is) stopping pod $RUNPOD_POD_ID"
runpodctl stop pod "$RUNPOD_POD_ID"
