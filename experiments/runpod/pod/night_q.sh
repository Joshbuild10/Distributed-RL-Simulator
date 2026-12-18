#!/usr/bin/env bash
# Session Q (2-GPU pod): full quantisation in the RL loop (runs.py phase Q: FP8 rollout weights, FP8 KV cache, FP8
# trainer, one at a time and all together), then two 1-GPU jobs side by side: the FP8 training layer benchmark vs
# width (fp8_width.sh, GPU 0) and the natural-length KV rerun (latency_sweep.sh MODES=natural, GPU 1).
# Start in tmux and walk away:   bash /workspace/runpod/pod/night_q.sh
# ~4 h. Results are packed into /workspace/results.tgz after every run; the pod stops itself at the end.
# Progress: tail -f /workspace/runs/night_q.log. Override the RL list with RUNS="...", skip the 1-GPU jobs with
# SKIP_BENCH=1 / SKIP_NATURAL=1.
set -uo pipefail
source /workspace/runpod.env
RUNS=${RUNS:-"qb-bf16 qb-w8 qb-t8 qb-w8t8 qs-bf16 qs-w8t8 qs-all8"}
LOG=/workspace/runs/night_q.log
say() { echo "$(date -Is) $*" | tee -a "$LOG"; }
pack() { bash "$RUNPOD_DIR/pod/pack.sh" >> "$LOG" 2>&1; }
echo "night_q.sh running (started $(date -Is))" > /workspace/runpod/NO_STOP
trap 'rm -f /workspace/runpod/NO_STOP' EXIT
say "night_q start; RL queue: $RUNS"
cd "$NEMO_DIR" && for m in Qwen/Qwen3-4B Qwen/Qwen3-8B; do
  uv run hf download "$m" > /dev/null 2>&1 && say "have $m" || say "DOWNLOAD FAILED: $m"
done
for id in $RUNS; do
  say "RL: $id"
  bash "$RUNPOD_DIR/pod/run_rl.sh" "$id" >> "$LOG.$id" 2>&1
  d=/workspace/runs/$id
  say "RL: $id -> $( [ -f "$d/DONE" ] && echo DONE || echo "FAILED/stopped (tail $d/stdout.log)" )"
  pack
done
pids=()
if [ "${SKIP_BENCH:-0}" != 1 ]; then
  say "FP8 layer benchmark on GPU 0"
  GPU=0 bash "$RUNPOD_DIR/pod/fp8_width.sh" >> "$LOG.fp8" 2>&1 & pids+=($!)
fi
if [ "${SKIP_NATURAL:-0}" != 1 ]; then
  say "natural-length KV rerun on GPU 1"
  GPUS=1 MODES=natural bash "$RUNPOD_DIR/pod/latency_sweep.sh" >> "$LOG.latency" 2>&1 & pids+=($!)
fi
for p in "${pids[@]}"; do wait "$p"; done
say "fp8_width: $(ls /workspace/runs/fp8_width/*.json 2>/dev/null | wc -l) files; natural: $(ls /workspace/runs/decode_latency/*natural*.json 2>/dev/null | wc -l) files"
pack
say "night_q done"
rm -f /workspace/runpod/NO_STOP
sync
bash "$RUNPOD_DIR/pod/stop_pod.sh" >> "$LOG" 2>&1 || true
