#!/usr/bin/env bash
# FP8 training speed-up vs model width: 4 dense layers of Qwen3-4B, Qwen3-32B, Llama 3.1 70B and one TP8 rank of
# Llama 3.1 405B, bf16 vs FP8 (NeMo's H100 recipe: blockwise; tensorwise for comparison), forward (log-prob pass)
# and fwd+bwd (training), at NeMo's 4k-token micro-batch and at 16k; plus the DeepSeek-V3 and Qwen3-30B-A3B MoE
# slices. One GPU, ~45 min. Results: /workspace/runs/fp8_width/<arch>_<config>.json; `analyse.py fp8width`.
#   bash fp8_width.sh                      # everything (GPU from $GPU, default 0)
#   ARCHS="l405tp8" bash fp8_width.sh      # one dense width
set -uo pipefail
export NVTE_FP8_BLOCK_SCALING_FP32_SCALES=1        # as NeMo's H100 FP8 recipe
ARCHS=${ARCHS:-"q4b q32b l70b l405tp8"}
G=""
for a in $ARCHS; do
  G+=" $a/dense:1 $a/dense:1:4096:0:none:blockwise $a/dense:1:4096:0:none:tensorwise $a/dense:4 $a/dense:4:4096:0:none:blockwise"
done
[ -z "${NO_MOE:-}" ] && G+=" dsv3/moe16:1 dsv3/moe16:1:4096:0:none:blockwise q30/moe16:1 q30/moe16:1:4096:0:none:blockwise"
OUT=${OUT:-/workspace/runs/fp8_width} GRID="$G" bash "$(dirname "$0")/moe_bench.sh"
