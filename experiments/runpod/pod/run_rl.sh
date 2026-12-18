#!/usr/bin/env bash
# Launch one registered run end to end:  bash run_rl.sh <id>        (FORCE=1 to redo a finished run)
#   resolve + check overrides -> record environment -> GPU log -> NeMo-RL GRPO -> export metrics -> DONE/FAILED
# On a cluster, run it on the HEAD node after ray_cluster.sh has joined every node.
set -uo pipefail
id=${1:?usage: run_rl.sh <run-id>}
source /workspace/runpod.env
HERE=$RUNPOD_DIR/pod
dir=/workspace/runs/$id
mkdir -p "$dir"
if [ -f "$dir/DONE" ] && [ "${FORCE:-0}" != 1 ]; then echo "[$id] already DONE (FORCE=1 to rerun)"; exit 0; fi
# A previous attempt's outputs would mix into this one (TensorBoard events, GPU log, dumps): move them aside.
# Other hosts' gpu_*.csv stay (cluster workers start their logs before the head launches).
if [ -e "$dir/DONE" ] || [ -e "$dir/FAILED" ] || [ -e "$dir/stdout.log" ] || [ -e "$dir/logs" ]; then
  old="$dir/attempt-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$old"
  for f in DONE FAILED stdout.log logs metrics.jsonl tags.txt lengths.jsonl lengths_meta.json timing.json \
           overrides.txt env.txt recipe.yaml "gpu_$(hostname).csv"; do [ -e "$dir/$f" ] && mv "$dir/$f" "$old/"; done
  echo "[$id] previous attempt moved to $old"
fi
cd "$NEMO_DIR"

# 1. Overrides, checked against the recipe before any GPU time is spent
python3 "$RUNPOD_DIR/runs.py" show "$id" > "$dir/run.json"
if ! uv run python "$HERE/nemo_cfg.py" emit --run "$id" --log-dir "$dir/logs" > "$dir/overrides.txt"; then
  echo "[$id] override resolution failed (see above). Nothing launched."; touch "$dir/FAILED"; exit 1
fi
recipe=$(uv run python "$HERE/nemo_cfg.py" path --run "$id")
cp "$recipe" "$dir/recipe.yaml"
mapfile -t OVR < "$dir/overrides.txt"
# EXTRA_OVR="key=value key2=value2": extra NeMo overrides for this launch (on-pod fixes without a re-upload)
if [ -n "${EXTRA_OVR:-}" ]; then read -ra _X <<< "$EXTRA_OVR"; OVR+=("${_X[@]}"); printf '%s\n' "${_X[@]}" >> "$dir/overrides.txt"; fi

# 2. Environment record
{
  echo "host: $(hostname)"; echo "date: $(date -Is)"
  echo "nemo_commit: $(git -C "$NEMO_DIR" rev-parse HEAD 2>/dev/null || echo 'n/a (image has no .git)')"
  echo "nemo_rl_version: $(uv run python -c 'import importlib.metadata as m; print(m.version("nemo-rl"))' 2>/dev/null)"
  echo "image: ${NEMO_IMAGE:-set NEMO_IMAGE=<tag> in the template to record it}"
  echo "driver: $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  echo "gpus: $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c | xargs)"
  echo "ray: ${RAY_ADDRESS:-local}"
} > "$dir/env.txt"
uv pip list 2>/dev/null | grep -Ei "^(torch|vllm|megatron|transformer.engine|ray|nemo) " >> "$dir/env.txt" || true

# 3. Extra env for this run (e.g. NCCL_IB_DISABLE=1), from runs.py
eval "$(python3 -c "import json,shlex;[print(f'export {k}={shlex.quote(v)}') for k,v in json.load(open('$dir/run.json'))['env'].items()]")"

# FlashInfer/TensorRT-LLM JIT-compiles FP8 block-scale GEMMs into this cache and fails if the folder is missing
mkdir -p "$HOME/.tensorrt_llm/tmp"

# SSH shells don't inherit the container's ENV (only PID 1 has it); Megatron needs this one
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
  TORCH_CUDA_ARCH_LIST=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^TORCH_CUDA_ARCH_LIST=//p')
  export TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-"9.0 10.0"}
fi
echo "  TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

# 4. Run
bash "$HERE/gpu_log.sh" start "$id"
trap 'bash "$HERE/gpu_log.sh" stop "$id"' EXIT
echo "[$id] start $(date -Is)"; echo "  recipe $recipe"; printf '  %s\n' "${OVR[@]}"
t0=$(date +%s)
# Time limit: RUN_TIMEOUT_MIN, else the run's max_min. A run that hits it is stopped with SIGINT and its data kept.
lim=${RUN_TIMEOUT_MIN:-$(python3 -c "import json;print(json.load(open('$dir/run.json')).get('max_min') or 0)")}
TO=(); [ "$lim" -gt 0 ] && TO=(timeout --signal=INT --kill-after=300 "${lim}m") && echo "  time limit ${lim} min"
"${TO[@]}" uv run python "${ENTRY:-examples/run_grpo.py}" --config "$recipe" "${OVR[@]}" 2>&1 | tee "$dir/stdout.log"
rc=${PIPESTATUS[0]}
t1=$(date +%s)
echo "{\"start\": $t0, \"end\": $t1, \"wall_s\": $((t1 - t0)), \"rc\": $rc}" > "$dir/timing.json"

# 5. Metrics out of TensorBoard
uv run python "$HERE/export_tb.py" "$dir" || echo "[$id] metric export failed; stdout.log still has the timing tables"
python3 "$HERE/extract_lengths.py" "$dir" || true
# A stopped/killed run can leave a local Ray cluster holding GPU memory; clear it (never on a multi-node cluster)
[ -z "${RAY_ADDRESS:-}" ] && uv run ray stop --force > /dev/null 2>&1
[ "$rc" = 124 ] && echo "[$id] hit its ${lim}-min limit: steps logged so far are kept (analyse.py compare works on them)"
if [ "$rc" = 0 ]; then touch "$dir/DONE"; echo "[$id] DONE in $(( (t1 - t0) / 60 )) min"
else touch "$dir/FAILED"; echo "[$id] FAILED rc=$rc after $(( (t1 - t0) / 60 )) min: tail -50 $dir/stdout.log"; fi
exit "$rc"
