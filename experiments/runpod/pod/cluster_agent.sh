#!/usr/bin/env bash
# Worker-node side of cluster_night.sh (nodes 1-3, after ray_cluster.sh worker). Talks to node 0 through files
# on the shared network volume (/workspace/runpod/cluster/). Start in tmux on each worker:
#   bash /workspace/runpod/pod/cluster_agent.sh            # nodes 1 and 2
#   bash /workspace/runpod/pod/cluster_agent.sh latency    # node 3: also runs the latency sweep in phase 2
# Logs GPUs for every cluster run; on PHASE2 (node 3 only) leaves Ray and runs the TP4/TP8 latency sweep, then
# TP1/TP2 + speculative decoding until node 0 says LATENCY_STOP; on SHUTDOWN terminates this node.
set -uo pipefail
source /workspace/runpod.env
ROLE=${1:-worker}
S=/workspace/runpod/cluster; mkdir -p "$S"
H=$(hostname); LOG=$S/agent_$H.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
IDS="m30-4n d32b-4n m30-4n-tcp m30-3n d8b-2n"
for i in $IDS; do bash "$RUNPOD_DIR/pod/gpu_log.sh" start "$i" > /dev/null; done
echo "$ROLE $(date -Is)" > "$S/alive_$H"
say "agent up ($ROLE); GPU logs on for: $IDS"

lat_pid=""
while [ ! -e "$S/SHUTDOWN" ]; do
  if [ "$ROLE" = latency ] && [ -e "$S/PHASE2" ] && [ -z "$lat_pid" ] && [ ! -e "$S/LATENCY_DONE" ]; then
    say "PHASE2: leaving Ray, starting latency sweep"
    bash "$RUNPOD_DIR/pod/ray_cluster.sh" stop >> "$LOG" 2>&1
    # this node takes no part in the phase-2 runs: drop its (idle) GPU logs there, so power figures stay clean
    for i in m30-3n d8b-2n; do bash "$RUNPOD_DIR/pod/gpu_log.sh" stop "$i"; rm -f "/workspace/runs/$i/gpu_$H.csv"; done
    unset RAY_ADDRESS                        # vLLM must not attach to the cluster's Ray
    ( TPS="4 8" MODES=fixed bash "$RUNPOD_DIR/pod/latency_sweep.sh"
      [ -e "$S/LATENCY_STOP" ] || TPS="1 2" MODES="fixed real" bash "$RUNPOD_DIR/pod/latency_sweep.sh"
    ) >> "$S/latency_$H.log" 2>&1 &
    lat_pid=$!
  fi
  if [ -n "$lat_pid" ] && ! kill -0 "$lat_pid" 2>/dev/null; then
    say "latency sweep finished"; touch "$S/LATENCY_DONE"; lat_pid=""
  fi
  if [ -n "$lat_pid" ] && [ -e "$S/LATENCY_STOP" ]; then
    say "LATENCY_STOP: stopping the sweep (finished configs are kept)"
    pkill -f latency_sweep.sh                # first the sweep, so it can't start the next config
    kill "$lat_pid" 2>/dev/null
    pkill -INT -f latency.py; sleep 30; pkill -KILL -f latency.py
    touch "$S/LATENCY_DONE"; lat_pid=""      # no wait: a stuck child must not keep this node alive
  fi
  # queue ended before phase 2 (deadline or early failure): nothing to stop, don't keep node 0 waiting
  if [ "$ROLE" = latency ] && [ -z "$lat_pid" ] && [ -e "$S/LATENCY_STOP" ] && [ ! -e "$S/LATENCY_DONE" ]; then
    touch "$S/LATENCY_DONE"
  fi
  sleep 20
done
for i in $IDS; do bash "$RUNPOD_DIR/pod/gpu_log.sh" stop "$i"; done
say "SHUTDOWN: terminating"
sync; bash "$RUNPOD_DIR/pod/terminate_self.sh" >> "$LOG" 2>&1 && say "terminate requested" \
  || say "terminate_self FAILED: terminate this node by hand"
