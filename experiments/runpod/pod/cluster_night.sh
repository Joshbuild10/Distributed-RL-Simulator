#!/usr/bin/env bash
# Session C unattended, on node 0 (the Ray head), after every worker runs cluster_agent.sh:
#   bash /workspace/runpod/pod/cluster_night.sh
# Phase 1 (32 GPUs): m30-4n (NCCL debug on), d32b-4n, m30-4n-tcp.
# Phase 2: node 3 leaves Ray for the latency sweep; nodes 0-2 run m30-3n, d8b-2n.
# Then the sweep is stopped, results packed onto the network volume, and every node terminates itself.
# Each run has a time limit (runs.py max_min) and the whole night a hard deadline (MAX_HOURS, default 8): at the
# deadline whatever is running is stopped, results packed, and the cluster terminated. Needs /workspace to be ONE
# network volume shared by all nodes (checked). NO_TERMINATE=1 packs but leaves the cluster running.
# SKIP_TCP=1 drops m30-4n-tcp (only meaningful if NeMo-RL passes the driver's env, NCCL_IB_DISABLE, to its workers).
# Progress: tail -f /workspace/runpod/cluster/night.log
set -uo pipefail
source /workspace/runpod.env
S=/workspace/runpod/cluster; mkdir -p "$S"
rm -f "$S"/{PHASE2,LATENCY_STOP,LATENCY_DONE,SHUTDOWN,DEADLINE}
LOG=$S/night.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
pack() { bash "$RUNPOD_DIR/pod/pack.sh" >> "$LOG" 2>&1; }
gpus() { (cd "$NEMO_DIR" && uv run ray status 2>/dev/null) | grep -oE '/[0-9.]+ GPU' | head -1 | tr -dc '0-9.' | cut -d. -f1; }
run() {                                    # run <id> [env...]: skips runs already DONE
  say "RL: $1"
  env "${@:2}" bash "$RUNPOD_DIR/pod/run_rl.sh" "$1" >> "$S/night.log.$1" 2>&1
  say "RL: $1 -> $( [ -f "/workspace/runs/$1/DONE" ] && echo DONE || echo "FAILED/stopped (tail /workspace/runs/$1/stdout.log)" )"
  pack
}
finish() {
  touch "$S/LATENCY_STOP"
  for _ in $(seq 1 30); do [ -e "$S/LATENCY_DONE" ] && break; sleep 20; done   # up to 10 min
  pack; say "packed: $(du -h /workspace/results.tgz | cut -f1)"
  if [ "${NO_TERMINATE:-0}" = 1 ]; then say "NO_TERMINATE=1: cluster left running"; exit 0; fi
  touch "$S/SHUTDOWN"; say "SHUTDOWN signalled; workers terminate within ~1 min"; sleep 120
  if bash "$RUNPOD_DIR/pod/terminate_self.sh" >> "$LOG" 2>&1; then say "terminate requested"; sleep 600; fi
  say "terminate_self failed or the node is still up: TERMINATE THE CLUSTER BY HAND"; exit 1
}

# 0. Checks: this is the Ray head (a bootstrap.sh run after ray_cluster.sh head rewrites runpod.env and drops
# RAY_ADDRESS; run_rl.sh would then start its own local Ray and stop it afterwards), shared volume, terminate
[ -n "${RAY_ADDRESS:-}" ] || { echo "RAY_ADDRESS not set in /workspace/runpod.env: rerun 'ray_cluster.sh head' (it re-adds it)"; exit 1; }
# shared volume (the three agents' files are visible here) and a working terminate
n=$(find "$S" -name "alive_*" -mmin -720 | wc -l)          # agents started in the last 12 h
[ "$n" -ge 3 ] || { echo "only $n worker agents visible in $S: is /workspace shared, and is cluster_agent.sh running on nodes 1-3?"; exit 1; }
find "$S" -name "alive_*" -mmin -720 -exec grep -l latency {} + | grep -q . || { echo "no agent with role 'latency' (node 3: cluster_agent.sh latency)"; exit 1; }
[ "${NO_TERMINATE:-0}" = 1 ] || bash "$RUNPOD_DIR/pod/terminate_self.sh" check > /dev/null \
  || { echo "terminate_self.sh check failed: fix it or use NO_TERMINATE=1"; exit 1; }
[ "$(gpus)" = 32 ] || { echo "Ray sees $(gpus) GPUs, not 32: join the workers first"; exit 1; }
say "cluster_night start: 32 GPUs, $n agents, deadline ${MAX_HOURS:-8} h"

# Hard deadline: stop whatever runs, then finish (pack + terminate)
# The timer checks the clock in short sleeps and quits as soon as this script is gone, so a Ctrl-C that ends one
# of its sleeps (or the queue) can never fire the deadline actions early.
me=$$
( end=$(( $(date +%s) + ${MAX_HOURS:-8} * 3600 ))
  while [ "$(date +%s)" -lt "$end" ]; do sleep 30; kill -0 "$me" 2>/dev/null || exit 0; done
  touch "$S/DEADLINE"; say "DEADLINE reached: stopping runs"
  pkill -INT -f run_grpo.py; sleep 300; kill -0 "$me" 2>/dev/null && pkill -KILL -f run_grpo.py ) &
dl=$!
# Kill the timer subshell itself (not its sleep first: that would let it run on into the deadline actions).
# Its orphaned sleep then just expires harmlessly.
trap 'kill $dl 2>/dev/null' EXIT

# Models (shared volume: download once; fast if already there)
cd "$NEMO_DIR" && for m in Qwen/Qwen3-30B-A3B Qwen/Qwen3-32B Qwen/Qwen3-8B; do
  uv run hf download "$m" > /dev/null 2>&1 && say "have $m" || say "DOWNLOAD FAILED: $m"; done
( for m in Qwen/Qwen2.5-72B-Instruct RedHatAI/Qwen3-32B-speculator.eagle3; do
    uv run hf download "$m" > /dev/null 2>&1 && say "have $m" || say "DOWNLOAD FAILED: $m"; done ) &
dlm=$!

# Phase 1
run m30-4n NCCL_DEBUG=INFO
say "m30-4n inter-node transport: $(grep -m1 -oE 'NET/(IB|Socket)[^ ]*' /workspace/runs/m30-4n/stdout.log || echo '?')"
[ -e "$S/DEADLINE" ] && finish
run d32b-4n
[ -e "$S/DEADLINE" ] && finish
if [ "${SKIP_TCP:-0}" != 1 ]; then run m30-4n-tcp; [ -e "$S/DEADLINE" ] && finish; fi

# Phase 2: release node 3, wait until Ray shows 24 GPUs
wait "$dlm"                                  # background downloads (the 72B must be there for node 3)
touch "$S/PHASE2"; say "PHASE2 signalled"
for _ in $(seq 1 30); do [ "$(gpus)" = 24 ] && break; sleep 20; done
say "Ray now sees $(gpus) GPUs"
run m30-3n
[ -e "$S/DEADLINE" ] && finish
run d8b-2n
say "all runs done"
finish
