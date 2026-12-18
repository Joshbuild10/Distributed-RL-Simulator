#!/usr/bin/env bash
# Small-batch decode latency (latency.py) over models x TP x precision, then speculative decoding on real
# math prompts, then rollout-like batches at natural lengths (natural:<cap>). One result file per config in /workspace/runs/decode_latency/ (finished configs are skipped,
# a failing config is logged and skipped).
#   bash latency_sweep.sh                     # every config whose TP fits the visible GPUs
#   GPUS=2,3 TPS="1 2" bash latency_sweep.sh  # only TP1/TP2 configs, on GPUs 2 and 3
#   TPS=4 bash latency_sweep.sh               # only the TP4 configs (4-GPU pod)
#   TPS="4 8" MODES=fixed bash latency_sweep.sh   # cluster node 3: TP4/TP8 incl. the 72B (MODES: fixed real natural)
set -uo pipefail
source /workspace/runpod.env
# A python that imports vllm: VLLM_BIN's venv, then NeMo's Ray worker venvs, then python3
PY=""
for p in "$(dirname "${VLLM_BIN:-/none/x}")/python" /opt/ray_venvs/*vllm*/bin/python /opt/ray_venvs/*/bin/python python3; do
  { [ -x "$p" ] || command -v "$p" > /dev/null; } && "$p" -c "import vllm" 2>/dev/null && { PY=$p; break; }
done
[ -n "$PY" ] || { echo "no python with vllm (VLLM_BIN=${VLLM_BIN:-unset}; tried /opt/ray_venvs/*)"; exit 1; }
echo "vllm python: $PY"
GPUS=${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}
NG=$(echo "$GPUS" | tr ',' '\n' | wc -l)
TPS=${TPS:-"1 2 4 8"}
MODES=${MODES:-"fixed real natural"}
out=/workspace/runs/decode_latency; mkdir -p "$out"
E8=RedHatAI/Qwen3-8B-speculator.eagle3
E32=RedHatAI/Qwen3-32B-speculator.eagle3
# model tp quant(-=bf16; fp8 = weights, kv8 = KV cache, fp8kv8 = both) mode spec(-=none). natural:<cap> = 32 prompts x NAT_GENS samples (default 8: 256
# sequences, ~20-60 min each at 16-32k; 32 would take hours and hit the timeout with nothing saved), lengths up
# to the cap. The 72B is skipped unless WITH_72B=1 (vLLM would otherwise download 145 GB on demand).
CONFIGS="
Qwen/Qwen3-8B  1 -   fixed -
Qwen/Qwen3-8B  1 fp8 fixed -
Qwen/Qwen3-8B  2 -   fixed -
Qwen/Qwen3-8B  2 fp8 fixed -
Qwen/Qwen3-32B 1 fp8 fixed -
Qwen/Qwen3-32B 2 -   fixed -
Qwen/Qwen3-32B 2 fp8 fixed -
Qwen/Qwen3-8B  1 -   real  -
Qwen/Qwen3-8B  1 -   real  ngram
Qwen/Qwen3-8B  1 -   real  eagle3:$E8
Qwen/Qwen3-32B 2 -   real  -
Qwen/Qwen3-32B 2 -   real  ngram
Qwen/Qwen3-32B 2 -   real  eagle3:$E32
Qwen/Qwen3-4B  1 -   natural:16384 -
Qwen/Qwen3-8B  1 -   natural:16384 -
Qwen/Qwen3-4B  1 -   natural:32768 -
Qwen/Qwen3-4B  1 -      natural:4096 -
Qwen/Qwen3-4B  1 fp8    natural:4096 -
Qwen/Qwen3-4B  1 kv8    natural:4096 -
Qwen/Qwen3-4B  1 fp8kv8 natural:4096 -
Qwen/Qwen3-4B  1 kv8    natural:16384 -
Qwen/Qwen3-4B  1 fp8kv8 natural:16384 -
Qwen/Qwen3-8B  1 -   natural:32768 -
Qwen/Qwen3-8B  4 -   fixed -
Qwen/Qwen3-32B 4 -   fixed -
Qwen/Qwen3-32B 4 fp8 fixed -
Qwen/Qwen3-32B 8 -   fixed -
Qwen/Qwen3-32B 8 fp8 fixed -
Qwen/Qwen2.5-72B-Instruct 4 -   fixed -
Qwen/Qwen2.5-72B-Instruct 8 -   fixed -
Qwen/Qwen2.5-72B-Instruct 4 fp8 fixed -
Qwen/Qwen2.5-72B-Instruct 8 fp8 fixed -
Qwen/Qwen2.5-72B-Instruct 2 fp8 fixed -
"
echo "$CONFIGS" | while read -r m tp q mode spec; do
  [ -z "$m" ] && continue
  [[ "$m" == *72B* ]] && [ "${WITH_72B:-0}" != 1 ] && continue
  [ "$tp" -gt "$NG" ] && continue
  case " $TPS " in *" $tp "*) ;; *) continue ;; esac
  case " $MODES " in *" ${mode%%:*} "*) ;; *) continue ;; esac
  cap=""; [[ "$mode" == natural:* ]] && { cap=${mode#natural:}; mode=natural; }
  tag="$(basename "$m")_tp${tp}_${mode}${cap}"
  [ "$q" != - ] && tag+="_q$q"
  [ "$spec" != - ] && tag+="_s${spec%%:*}"
  [ -f "$out/$tag.json" ] && { echo "skip $tag"; continue; }
  gpus=$(echo "$GPUS" | cut -d, -f1-"$tp")
  args=(--model "$m" --tp "$tp" --mode "$mode" --out "$out/$tag.json")
  case "$q" in fp8) args+=(--quant fp8) ;; kv8) args+=(--kv-dtype fp8) ;; fp8kv8) args+=(--quant fp8 --kv-dtype fp8) ;; esac
  [ "$spec" != - ] && args+=(--spec "$spec")
  [ "$mode" = real ] && args+=(--batches 1,8)
  lim=${CFG_TIMEOUT_MIN:-60}
  [ -n "$cap" ] && { args+=(--cap "$cap" --gens "${NAT_GENS:-8}"); lim=${NAT_TIMEOUT_MIN:-120}; }
  echo "== $tag on GPUs $gpus ($(date +%T))"
  CUDA_VISIBLE_DEVICES=$gpus timeout --kill-after=60 "${lim}m" "$PY" "$RUNPOD_DIR/pod/latency.py" "${args[@]}" < /dev/null > "$out/$tag.log" 2>&1 \
    && grep -E "b=|==|natural" "$out/$tag.log" | tail -5 \
    || { echo "   FAILED: tail $out/$tag.log"; tail -3 "$out/$tag.log"; }
done
