#!/usr/bin/env bash
# Decode-sweep progress:  watch -n 60 bash /workspace/runpod/pod/progress.sh      (Ctrl-C to leave)
L=/workspace/runs/decode
GRID=${GRID:-"1024:64 1024:256 1024:1024 4096:64 4096:256 4096:1024 16384:64 16384:256"}
n=$(echo $GRID | wc -w)
bar() { local d=$1 t=$2 w=24 f; f=$(( t ? d * w / t : 0 )); printf "[%-${w}s] %2d/%d" "$(printf '#%.0s' $(seq 1 $f) 2>/dev/null | head -c $f)" "$d" "$t"; }
tot=0; done_all=0
for m in Qwen3-8B_tp1 Qwen3-14B_tp1 Qwen3-30B-A3B_tp1 Qwen3-32B_tp2; do
  d=$(ls $L/${m}_out*.json 2>/dev/null | wc -l); done_all=$((done_all + d)); tot=$((tot + n))
  printf "%-20s " "$m"; bar "$d" "$n"; echo
done
printf "%-20s " "TOTAL"; bar "$done_all" "$tot"; echo; echo
for f in $L/sweep_gpu0.log $L/sweep_gpu1.log $L/sweep_32b.log; do
  [ -f "$f" ] || continue
  cur=$(grep "^== " "$f" | tail -1)
  [ -n "$cur" ] && echo "$(basename $f .log): running ${cur#== }"
done
echo; cat $L/sweep_status.txt 2>/dev/null
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>/dev/null | sed 's/^/GPU /'
