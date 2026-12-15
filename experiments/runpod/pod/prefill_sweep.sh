#!/usr/bin/env bash
# Prefill throughput: long random prompts, 1 output token, so the time is (almost) all prefill. Tests the
# model's prefill term (never measured; agentic coding is ~200:1 input:output). Uses decode_sweep.sh.
# Default: Qwen3-8B on GPU 0 || Qwen3-14B on GPU 1, inputs 2k/8k/32k at ~2M prompt tokens per config.
#   bash /workspace/runpod/pod/prefill_sweep.sh        (~20-30 min)
# Results: /workspace/runs/prefill/<model>_tp1_in<IN>_out1_n<N>.json
set -uo pipefail
source /workspace/runpod.env
S=$RUNPOD_DIR/pod/decode_sweep.sh; O=/workspace/runs/prefill; mkdir -p "$O"
export OUT_DIR=$O NO_GPULOG=1
bash "$RUNPOD_DIR/pod/gpu_log.sh" start prefill
trap 'bash "$RUNPOD_DIR/pod/gpu_log.sh" stop prefill' EXIT
sweep() {   # $1 model, $2 GPU
  for cfg in 2048:1024 8192:256 32768:64; do
    IN=${cfg%%:*} GPUS=$2 GRID="1:${cfg##*:}" MODELS="$1:1" bash "$S"
  done
}
sweep Qwen/Qwen3-8B 0 > "$O/sweep_gpu0.log" 2>&1 &
p0=$!
sweep Qwen/Qwen3-14B 1 > "$O/sweep_gpu1.log" 2>&1 &
p1=$!
wait "$p0" "$p1"
echo "prefill done: $(ls "$O"/*.json 2>/dev/null | wc -l) result files (expect 6)"; tail -3 "$O"/sweep_gpu*.log
