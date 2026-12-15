#!/usr/bin/env bash
# Intra-node NCCL bandwidth at 2, 4 and 8 GPUs (~5-10 min). Needs the GPUs free.
#   bash /workspace/runpod/pod/nccl_bw.sh
# Results: /workspace/runs/nccl/nccl_bw.jsonl (+ .log); topology in topo.txt
set -uo pipefail
source /workspace/runpod.env
O=/workspace/runs/nccl; mkdir -p "$O"; rm -f "$O/nccl_bw.jsonl"
nvidia-smi topo -m > "$O/topo.txt" 2>&1
cd "$NEMO_DIR"
for n in 2 4 8; do
  OUT=$O/nccl_bw.jsonl uv run python -m torch.distributed.run --standalone --nproc_per_node "$n" \
    "$RUNPOD_DIR/pod/nccl_bw.py" 2>&1 | grep -v -i "warning" | tee -a "$O/nccl_bw.log"
done
