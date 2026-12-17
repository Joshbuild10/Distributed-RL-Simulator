#!/usr/bin/env bash
# Second overnight queue (2- or 4-GPU pod): rollout pipelining + in-loop FP8 (runs.py phase K), then
# small-batch decode latency, speculative decoding and natural-length rollouts (latency_sweep.sh). Start it in tmux and walk away:
#   bash /workspace/runpod/pod/night_k.sh
# 2 GPUs: RL queue, then the latency sweep (~7-8 h in all).
# 4 GPUs: RL on GPUs 0,1 while the TP1/TP2 latency configs run on GPUs 2,3; then the TP4 configs (~4.5 h).
# Results are re-packed into /workspace/results.tgz after every run, so stopping the pod at any point loses
# at most the run in progress. Progress: tail -f /workspace/runs/night_k.log
# At the end the pod stops itself (GPU billing ends, the pod and its volume stay). END=terminate removes the pod
# instead: only safe with a NETWORK volume at /workspace (it outlives the pod; a pod volume is deleted with it),
# so it also needs NETWORK_VOLUME=1, and falls back to stopping if termination is refused or fails.
# Override the RL list with RUNS="...", skip latency with SKIP_LATENCY=1.
set -uo pipefail
source /workspace/runpod.env
RUNS=${RUNS:-"ks1 ks2 ks4 ks8 ks1-fp8 kb1 kb4 kb1-fp8 ks1-r"}
LOG=/workspace/runs/night_k.log
NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
pack() { bash "$RUNPOD_DIR/pod/pack.sh" >> "$LOG" 2>&1; }
echo "night_k.sh running (started $(date -Is))" > /workspace/runpod/NO_STOP
trap 'rm -f /workspace/runpod/NO_STOP' EXIT
say "night_k start on $NG GPUs; RL queue: $RUNS"

cd "$NEMO_DIR" && for m in Qwen/Qwen3-4B Qwen/Qwen3-8B Qwen/Qwen3-32B \
    RedHatAI/Qwen3-8B-speculator.eagle3 RedHatAI/Qwen3-32B-speculator.eagle3; do
  uv run hf download "$m" > /dev/null 2>&1 && say "have $m" || say "DOWNLOAD FAILED: $m"
done

lat_pid=""
if [ "${SKIP_LATENCY:-0}" != 1 ] && [ "$NG" -ge 4 ]; then
  say "latency TP1/TP2 on GPUs 2,3 (parallel with RL)"
  GPUS=2,3 TPS="1 2" bash "$RUNPOD_DIR/pod/latency_sweep.sh" >> "$LOG.latency" 2>&1 &
  lat_pid=$!
  export CUDA_VISIBLE_DEVICES=0,1                    # RL runs see only GPUs 0,1
fi

for id in $RUNS; do
  say "RL: $id"
  bash "$RUNPOD_DIR/pod/run_rl.sh" "$id" >> "$LOG.$id" 2>&1
  d=/workspace/runs/$id
  say "RL: $id -> $( [ -f "$d/DONE" ] && echo DONE || echo "FAILED/stopped (tail $d/stdout.log)" )"
  pack
done
unset CUDA_VISIBLE_DEVICES

if [ "${SKIP_LATENCY:-0}" != 1 ]; then
  if [ -n "$lat_pid" ]; then
    wait "$lat_pid"; say "latency TP1/TP2 done"; pack
    say "latency TP4"; TPS=4 bash "$RUNPOD_DIR/pod/latency_sweep.sh" >> "$LOG.latency" 2>&1
  else
    say "latency sweep"; bash "$RUNPOD_DIR/pod/latency_sweep.sh" >> "$LOG.latency" 2>&1
  fi
  say "latency: $(ls /workspace/runs/decode_latency/*.json 2>/dev/null | wc -l) result files"
fi
pack
say "night_k done"
rm -f /workspace/runpod/NO_STOP
sync
if [ "${END:-stop}" = terminate ] && [ "${NETWORK_VOLUME:-0}" = 1 ] && [ -s /workspace/results.tgz ]; then
  say "terminating the pod (network volume keeps /workspace)"
  bash "$RUNPOD_DIR/pod/terminate_self.sh" >> "$LOG" 2>&1 && exit 0
  say "terminate failed or refused: stopping instead"
elif [ "${END:-stop}" = terminate ]; then
  say "END=terminate but NETWORK_VOLUME=1 not set or no results.tgz: stopping instead"
fi
bash "$RUNPOD_DIR/pod/stop_pod.sh" >> "$LOG" 2>&1 || true
