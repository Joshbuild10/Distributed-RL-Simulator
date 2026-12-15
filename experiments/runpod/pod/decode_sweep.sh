#!/usr/bin/env bash
# E1a: vLLM offline throughput, isolated from RL. Fixed-length outputs (the random dataset ignores EOS), so the
# decode roofline, KV capacity and the MoE decode correction are tested at known lengths.
#   bash decode_sweep.sh                       # full grid
#   MODELS="Qwen/Qwen3-8B:1" bash decode_sweep.sh   # one model:TP
#   GPUS=2,3 MODELS="Qwen/Qwen3-30B-A3B:2" bash decode_sweep.sh   # run two sweeps side by side on disjoint GPUs
# Results: /workspace/runs/decode/<model>_tp<TP>_out<OUT>_n<N>.json
set -uo pipefail
source /workspace/runpod.env
if [ -z "${VLLM_BIN:-}" ]; then
  echo "No vllm CLI found. Installing into /workspace/vllm-venv (~5 min, once per volume)..."
  uv venv /workspace/vllm-venv && uv pip install --python /workspace/vllm-venv/bin/python vllm || exit 1
  VLLM_BIN=/workspace/vllm-venv/bin/vllm
  sed -i "s#^export VLLM_BIN=.*#export VLLM_BIN=$VLLM_BIN#" /workspace/runpod.env
fi
MODELS=${MODELS:-"Qwen/Qwen3-8B:1 Qwen/Qwen3-14B:1 Qwen/Qwen3-30B-A3B:2 Qwen/Qwen3-32B:2"}
GRID=${GRID:-"1024:64 1024:256 1024:1024 4096:64 4096:256 4096:1024 16384:64 16384:256"}   # OUT:N_PROMPTS
IN=${IN:-512}
out=/workspace/runs/decode; mkdir -p "$out"
# Optional precision variants (tagged into the file name): QUANT=fp8 (weights + activations, vLLM online FP8),
# KV_DTYPE=fp8 (KV cache)
sfx=""; extra=()
[ -n "${QUANT:-}" ] && { sfx+="_q$QUANT"; extra+=(--quantization "$QUANT"); }
[ -n "${KV_DTYPE:-}" ] && { sfx+="_kv$KV_DTYPE"; extra+=(--kv-cache-dtype "$KV_DTYPE"); }
if [ "${NO_GPULOG:-0}" != 1 ]; then      # decode_all.sh runs one logger for both parallel sweeps
  bash "$RUNPOD_DIR/pod/gpu_log.sh" start decode
  trap 'bash "$RUNPOD_DIR/pod/gpu_log.sh" stop decode' EXIT
fi
"$VLLM_BIN" --version > "$out/vllm_version.txt" 2>&1
for mt in $MODELS; do
  m=${mt%%:*}; tp=${mt##*:}
  gpus=${GPUS:-$(seq -s, 0 $((tp - 1)))}
  for g in $GRID; do
    o=${g%%:*}; n=${g##*:}
    tag="$(basename "$m")_tp${tp}_out${o}_n${n}${sfx}"
    [ -f "$out/$tag.json" ] && { echo "skip $tag"; continue; }
    echo "== $tag on GPUs $gpus  ($(date +%T))"
    CUDA_VISIBLE_DEVICES=$gpus "$VLLM_BIN" bench throughput --model "$m" --tensor-parallel-size "$tp" \
      --dataset-name random --random-input-len "$IN" --random-output-len "$o" --num-prompts "$n" \
      --max-model-len $((IN + o + 64)) "${extra[@]}" --output-json "$out/$tag.json" 2>&1 | tail -4
  done
done
