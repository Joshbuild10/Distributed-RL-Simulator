#!/usr/bin/env bash
# Progress of cluster_night.sh, from any node (the volume is shared):
#   watch -n 30 bash /workspace/runpod/pod/cluster_progress.sh        (Ctrl-C to leave)
S=/workspace/runpod/cluster; R=/workspace/runs
RUNS="m30-4n d32b-4n m30-4n-tcp m30-3n d8b-2n"
bar() { local d=$1 t=$2 w=30 f; [ "$t" -gt 0 ] || t=1; f=$(( d * w / t )); [ "$f" -gt "$w" ] && f=$w
        printf "[%-${w}s] %3d/%-3d" "$(printf '#%.0s' $(seq 1 $f) 2>/dev/null | head -c $f)" "$d" "$t"; }
now=$(date +%s)
start=$(stat -c %Y "$S/night.log" 2>/dev/null)
st=$(grep "cluster_night start" "$S/night.log" 2>/dev/null | tail -1 | cut -d' ' -f1)
[ -n "$st" ] && start=$(date -d "$st" +%s)
phase="setup"; [ -n "$st" ] && phase="1 (32 GPUs)"; st_s=${start:-0}; [ -e "$S/PHASE2" ] && phase="2 (24 GPUs + latency on node 3)"
[ -e "$S/SHUTDOWN" ] && phase="SHUTDOWN"; [ -e "$S/DEADLINE" ] && phase="$phase  ** DEADLINE HIT **"
echo "phase: $phase"
if [ -n "$st" ]; then
  el=$(( (now - start) / 60 )); left=$(( ${MAX_HOURS:-8} * 60 - el ))
  echo "elapsed ${el} min; hard deadline in ${left} min"
fi
echo
for id in $RUNS; do
  d=$R/$id
  steps=$(python3 -c "import json;print(json.load(open('$d/run.json'))['steps'])" 2>/dev/null || echo 0)
  lim=$(python3 -c "import json;print(json.load(open('$d/run.json')).get('max_min') or 0)" 2>/dev/null || echo 0)
  fresh() { [ -e "$1" ] && [ "$(stat -c %Y "$1")" -ge "$st_s" ]; }
  if fresh "$d/DONE"; then s="DONE"
  elif fresh "$d/FAILED"; then s="FAILED"
  elif fresh "$d/stdout.log" && [ $(( now - $(stat -c %Y "$d/stdout.log") )) -lt 600 ]; then s="running"
  elif fresh "$d/stdout.log"; then s="stalled?"      # no output for 10 min
  else s="pending"; fi
  # NeMo prints a "Step N/M" header per training step
  cur=$(grep -oE "Step [0-9]+/[0-9]+" "$d/stdout.log" 2>/dev/null | tail -1 | grep -oE "^Step [0-9]+" | grep -oE "[0-9]+")
  [ "$s" = pending ] && cur=0
  cur=${cur:-0}; [ "$s" = DONE ] && cur=$steps
  t0=$(grep "RL: $id\$" "$S/night.log" 2>/dev/null | tail -1 | cut -d' ' -f1)
  mins=""; [ -n "$t0" ] && [ "$s" != pending ] && mins="$(( (now - $(date -d "$t0" +%s)) / 60 )) min"
  [ "$s" = running ] && [ "$lim" -gt 0 ] && mins="$mins of ${lim} limit"
  printf "%-11s %-9s " "$id" "$s"; bar "$cur" "$steps"; echo "  $mins"
done
echo
lat=$(ls "$R"/decode_latency/*.json 2>/dev/null | wc -l)
cur=$(grep "^== " "$S"/latency_*.log 2>/dev/null | tail -1 | sed 's/.*== //')
printf "%-21s " "latency (node 3)"; bar "$lat" 23; echo "  ${cur:+now: $cur}"
[ -e "$S/LATENCY_DONE" ] && echo "  latency sweep finished"
echo
echo "last events:"; tail -4 "$S/night.log" 2>/dev/null | sed 's/^/  /'
fails=$(grep -h "FAILED" "$S"/latency_*.log 2>/dev/null | wc -l); [ "$fails" -gt 0 ] && echo "  latency configs failed: $fails (see $S/latency_*.log)"
echo; echo "this node's GPUs:"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,power.draw --format=csv,noheader 2>/dev/null | sed 's/^/  /' | paste - -
