#!/usr/bin/env bash
# Does MoE trainer efficiency depend on model width? One expert-parallel rank's slice of a layer (16 local experts,
# ~T/2 tokens each) of Qwen3-30B-A3B, Qwen3-235B-A22B and DeepSeek-V3, on one GPU, same pod for all three (host-bound
# timings depend on the CPU). Per model: dropless eager at NeMo's 4k-token micro-batch; sync-free (capacity 1.0) with
# the forward and the training pass replayed as CUDA graphs (each checked against eager); the 16k GPU-bound
# reference; and the dense control at 4k and 16k. ~60 min. Results: /workspace/runs/moe_width/<arch>_<config>.json
#   bash moe_width.sh                       # all three models
#   ARCHS="dsv3" bash moe_width.sh          # one model
#   EXTRA="--layers 2" ARCHS=dsv3 bash ...  # if DeepSeek-V3 runs out of memory
set -uo pipefail
ARCHS=${ARCHS:-"q30 q235 dsv3"}
G=""
for a in $ARCHS; do
  G+=" $a/moe16:1 $a/moe16:1:4096:1.0:fwd $a/moe16:1:4096:1.0:train $a/moe16:4:4096:1.0 $a/dense:1 $a/dense:4"
done
OUT=${OUT:-/workspace/runs/moe_width} GRID="$G" bash "$(dirname "$0")/moe_bench.sh"
