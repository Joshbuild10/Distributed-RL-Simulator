#!/usr/bin/env bash
# Unattended overnight queue for the 2-GPU pod. Start it in its own tmux window and walk away:
#   bash /workspace/runpod/pod/overnight.sh
#   0. downloads the small models (network only: safe while the bf16 decode sweep is still running)
#   1. waits until that sweep has finished (no decode_all.sh / decode_sweep.sh / vllm bench process left)
#   C. FP8 decode sweep (8B on GPU 0 || 30B-A3B on GPU 1), then FP8 KV-cache at 16k; then the RL runs:
#      o-b1k (bf16 reference) and o-b1k-fp8 (FP8 rollout in NeMo-RL)
#   A. batch scaling: o-b256, o-b4k        B. long context: o-long        F. off-policy depth: o-age2, o-age4
# Every RL run has a time limit (runs.py max_min) and results are re-packed after EVERY step of the queue, so
# /workspace/results.tgz is always current: stopping the pod at any point loses at most the run in progress
# (and even that run's logged steps are recovered by pack.sh). Progress: tail /workspace/runs/overnight.log
# Override the RL list with RUNS="...", skip the decode part with SKIP_DECODE=1.
set -uo pipefail
source /workspace/runpod.env
RUNS=${RUNS:-"o-b1k o-b1k-fp8 o-b256 o-b4k o-long o-age2 o-age4"}
LOG=/workspace/runs/overnight.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
pack() { bash "$RUNPOD_DIR/pod/pack.sh" >> "$LOG" 2>&1; }
say "overnight start; RL queue: $RUNS"
cd "$NEMO_DIR" && for m in Qwen/Qwen3-1.7B; do uv run hf download "$m" > /dev/null && say "have $m"; done
echo "overnight.sh queue running (started $(date -Is))" > /workspace/runpod/NO_STOP
trap 'rm -f /workspace/runpod/NO_STOP' EXIT
# GPUs count as free only after 3 consecutive idle checks: another chained command may start the next sweep
# up to a minute after the previous one ends
idle=0
while [ "$idle" -lt 3 ]; do
  if pgrep -f "decode_all.sh|decode_sweep.sh|vllm bench" > /dev/null; then idle=0; else idle=$((idle + 1)); fi
  sleep 60
done
say "GPUs free (bf16 decode sweep finished)"
# Finish the bf16 sweep if anything is missing (already-measured configs are skipped): Qwen3-32B at TP 2
if [ "${SKIP_DECODE:-0}" != 1 ]; then
  say "bf16 decode: Qwen3-32B TP 2 (skips configs already done)"
  MODELS="Qwen/Qwen3-32B:2" bash "$RUNPOD_DIR/pod/decode_sweep.sh" > /workspace/runs/decode/sweep_32b_overnight.log 2>&1
fi
pack

if [ "${SKIP_DECODE:-0}" != 1 ]; then
  S=$RUNPOD_DIR/pod/decode_sweep.sh; L=/workspace/runs/decode
  export NO_GPULOG=1
  bash "$RUNPOD_DIR/pod/gpu_log.sh" start decode-fp8
  G="1024:64 1024:256 4096:256 16384:64"          # memory-bound, compute-bound, mid, KV-limited: same as bf16
  say "C: FP8 decode sweep"
  QUANT=fp8 GPUS=0 GRID="$G" MODELS="Qwen/Qwen3-8B:1" bash "$S" > "$L/sweep_fp8_gpu0.log" 2>&1 &
  p0=$!
  QUANT=fp8 GPUS=1 GRID="$G" MODELS="Qwen/Qwen3-30B-A3B:1" bash "$S" > "$L/sweep_fp8_gpu1.log" 2>&1 &
  p1=$!
  wait "$p0" "$p1"
  say "C: FP8 KV cache at 16k (KV-capacity-limited)"
  KV_DTYPE=fp8 GPUS=0 GRID="16384:64" MODELS="Qwen/Qwen3-8B:1" bash "$S" > "$L/sweep_kvfp8_gpu0.log" 2>&1 &
  p0=$!
  KV_DTYPE=fp8 GPUS=1 GRID="16384:64" MODELS="Qwen/Qwen3-30B-A3B:1" bash "$S" > "$L/sweep_kvfp8_gpu1.log" 2>&1 &
  p1=$!
  wait "$p0" "$p1"
  bash "$RUNPOD_DIR/pod/gpu_log.sh" stop decode-fp8
  say "C: decode done ($(ls "$L"/*fp8*.json 2>/dev/null | wc -l) fp8 result files)"; pack
fi

for id in $RUNS; do
  say "RL: $id"
  bash "$RUNPOD_DIR/pod/run_rl.sh" "$id" >> "$LOG.$id" 2>&1
  d=/workspace/runs/$id
  say "RL: $id -> $( [ -f "$d/DONE" ] && echo DONE || echo "FAILED/stopped (tail $d/stdout.log)" )"
  pack
done
say "overnight done"
rm -f /workspace/runpod/NO_STOP
bash "$RUNPOD_DIR/pod/stop_pod.sh" >> "$LOG" 2>&1 || true
