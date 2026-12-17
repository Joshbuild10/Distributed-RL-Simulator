#!/usr/bin/env bash
# Terminate THIS node (Instant Cluster nodes can't be stopped, only terminated). Its container disk is deleted;
# the network volume at /workspace survives. Refuses unless /workspace is a mounted volume.
#   bash terminate_self.sh            # terminate
#   bash terminate_self.sh check      # only check that it would work (runpodctl + this node's id + API key)
eval "$(tr "\0" "\n" < /proc/1/environ 2>/dev/null | grep -E "^(RUNPOD_POD_ID|RUNPOD_API_KEY)=" | sed "s/^/export /")"
command -v runpodctl >/dev/null || { echo "[terminate] runpodctl not installed (wget -qO- cli.runpod.net | bash)"; exit 1; }
[ -n "${RUNPOD_POD_ID:-}" ] || { echo "[terminate] RUNPOD_POD_ID unknown"; exit 1; }
mountpoint -q /workspace || { echo "[terminate] /workspace is not a mounted volume: refusing (results would be lost)"; exit 1; }
if [ "${1:-}" = check ]; then
  runpodctl get pod "$RUNPOD_POD_ID" && echo "[terminate] check ok: $(hostname) = pod $RUNPOD_POD_ID"
  exit $?
fi
echo "[terminate] $(date -Is) $(hostname): removing pod $RUNPOD_POD_ID"
sync
runpodctl remove pod "$RUNPOD_POD_ID"
