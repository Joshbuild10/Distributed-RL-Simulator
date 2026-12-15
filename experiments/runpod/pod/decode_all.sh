#!/usr/bin/env bash
# The whole E1a decode sweep, unattended, on a 2-GPU pod:
#   GPU 0: Qwen3-8B then Qwen3-14B   ||   GPU 1: Qwen3-30B-A3B      (in parallel)
#   then, only after BOTH finish:     Qwen3-32B at TP 2 on both GPUs
# Logs: /workspace/runs/decode/sweep_*.log. Progress: bash progress.sh. AUTO_STOP=1 stops the pod at the end.
#   AUTO_STOP=1 bash /workspace/runpod/pod/decode_all.sh
# GRID=... is passed through (default: the full 8-config grid in decode_sweep.sh).
set -uo pipefail
source /workspace/runpod.env
S=$RUNPOD_DIR/pod/decode_sweep.sh
L=/workspace/runs/decode; mkdir -p "$L"
export NO_GPULOG=1
bash "$RUNPOD_DIR/pod/gpu_log.sh" start decode
trap 'bash "$RUNPOD_DIR/pod/gpu_log.sh" stop decode' EXIT
echo "$(date -Is) start" > "$L/sweep_status.txt"
GPUS=0 MODELS="Qwen/Qwen3-8B:1 Qwen/Qwen3-14B:1" bash "$S" > "$L/sweep_gpu0.log" 2>&1 &
p0=$!
GPUS=1 MODELS="Qwen/Qwen3-30B-A3B:1" bash "$S" > "$L/sweep_gpu1.log" 2>&1 &
p1=$!
wait "$p0" "$p1"
echo "$(date -Is) phase 1 done (8B, 14B, 30B-A3B); starting 32B" >> "$L/sweep_status.txt"
MODELS="Qwen/Qwen3-32B:2" bash "$S" > "$L/sweep_32b.log" 2>&1
echo "$(date -Is) all done: $(ls "$L"/*.json 2>/dev/null | wc -l) result files" >> "$L/sweep_status.txt"
cat "$L/sweep_status.txt"
if [ "${AUTO_STOP:-0}" = 1 ]; then bash "$RUNPOD_DIR/pod/pack.sh"; bash "$RUNPOD_DIR/pod/stop_pod.sh"; fi
