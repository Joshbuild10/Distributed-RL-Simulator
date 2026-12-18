#!/usr/bin/env bash
# MoE vs dense layer benchmark on one GPU (moe_layer_bench.py), with NeMo-RL's own Megatron-Core + Transformer
# Engine (the Megatron policy worker's venv). ~15 min. Results: /workspace/runs/moe_bench/<mode>_b<batch>.json
#   bash moe_bench.sh                      # full grid on GPU 0
#   GPU=1 GRID="moe:1" bash moe_bench.sh   # one config on GPU 1
# Finished configs are skipped; a failing one is logged and skipped.
set -uo pipefail
[ -f /workspace/runpod.env ] && source /workspace/runpod.env
RUNPOD_DIR=${RUNPOD_DIR:-/workspace/runpod}
# Single process on one GPU: drop cluster settings a shared runpod.env may carry (ens1 interface, Ray address)
unset NCCL_SOCKET_IFNAME GLOO_SOCKET_IFNAME RAY_ADDRESS NCCL_IB_HCA
out=${OUT:-/workspace/runs/moe_bench}; mkdir -p "$out"
PY=${MCORE_PY:-}
if [ -z "$PY" ]; then
  # Megatron policy worker's venv first (actor_venvs.tsv maps Ray actors to venvs), then every other candidate
  cands=$(grep -i megatron /opt/actor_venvs.tsv 2>/dev/null | grep -o '/[^[:space:]]*' | sed 's#/bin/python$##' | sed 's#$#/bin/python#')
  for p in /opt/ray_venvs/*.workers.megatron_policy_worker.MegatronPolicyWorker/bin/python \
           $cands /opt/ray_venvs/*megatron*/bin/python /opt/ray_venvs/*/bin/python /opt/nemo_rl_venv/bin/python \
           /opt/nemo-rl/venvs/*/bin/python /opt/nemo-rl/.venv/bin/python; do
    [ -x "$p" ] && "$p" -c "import megatron.core, transformer_engine.pytorch" 2>/dev/null && { PY=$p; break; }
  done
fi
if [ -z "$PY" ]; then
  echo "no python with megatron.core + transformer_engine found. Import errors per candidate:"
  for p in /opt/ray_venvs/*/bin/python /opt/nemo_rl_venv/bin/python; do
    [ -x "$p" ] && echo "  $p: $("$p" -c "import megatron.core, transformer_engine.pytorch" 2>&1 | tail -1)"
  done
  echo "set MCORE_PY=<path> to choose one"; exit 1
fi
# SSH shells lack the container's CUDA_HOME (Transformer Engine / fused kernels may JIT-compile)
if [ -z "${CUDA_HOME:-}" ]; then
  CUDA_HOME=$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n 's/^CUDA_HOME=//p'); export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
fi
echo "python: $PY" | tee "$out/versions.txt"
"$PY" -c "import torch, megatron.core as m, transformer_engine as te; print('torch', torch.__version__, '| mcore', getattr(m, '__version__', '?'), '| te', te.__version__)" | tee -a "$out/versions.txt"
# GRID entries: [arch/]mode:batch[:seq[:capacity[:graph[:fp8]]]], fp8 = blockwise | tensorwise | delayed; graph = fwd | train (CUDA-graph replay of that pass). Batch scaling, the token-count floor (seq 512-4096 at batch 1) and the
# sync-free variant (capacity factor 1.0, padded). FORCE=1 reruns finished configs.
GRID=${GRID:-"moe16:1 dense:1 moe16:4 dense:4 moe:1 moe:4 moe:8 dense:8 \
moe16:1:512 moe16:1:1024 moe16:1:2048 dense:1:512 dense:1:1024 dense:1:2048 \
moe16:1:4096:1.0 moe16:4:4096:1.0 moe:1:4096:1.0 \
moe16:1:4096:1.0:fwd moe16:1:4096:1.0:train dense:1:4096:0:fwd dense:1:4096:0:train \
moe16:4:4096:1.0:fwd moe16:4:4096:1.0:train"}
for g in $GRID; do
  arch=q30; pre=""
  if [[ "$g" == */* ]]; then arch=${g%%/*}; g=${g#*/}; pre="${arch}_"; fi    # arch/mode:... (moe_width.sh)
  IFS=: read -r mode b seq cap graph fp8 <<< "$g"
  seq=${seq:-4096}; cap=${cap:-0}; graph=${graph:-none}; fp8=${fp8:-none}
  tag=${pre}${mode}_b${b}; [ "$seq" != 4096 ] && tag+="_s$seq"; [ "$cap" != 0 ] && tag+="_cap$cap"; [ "$graph" != none ] && tag+="_g$graph"; [ "$fp8" != none ] && tag+="_fp8$fp8"
  [ -f "$out/$tag.json" ] && [ "${FORCE:-0}" != 1 ] && { echo "skip $tag"; continue; }
  CUDA_VISIBLE_DEVICES=${GPU:-0} timeout 20m "$PY" "$RUNPOD_DIR/pod/moe_layer_bench.py" --arch "$arch" --mode "$mode" --batch "$b" \
    --seq "$seq" --capacity "$cap" --graph "$graph" --fp8 "$fp8" --out "$out/$tag.json" ${EXTRA:-} < /dev/null > "$out/$tag.log" 2>&1
  if [ -f "$out/$tag.json" ]; then grep -E "^(==|  )" "$out/$tag.log"; else echo "== $tag FAILED: tail $out/$tag.log"; tail -5 "$out/$tag.log"; fi
done
