#!/usr/bin/env bash
# 1 Hz per-GPU log (util, memory, power, SM clock) into /workspace/runs/<id>/gpu_<host>.csv
#   gpu_log.sh start <id>   |   gpu_log.sh stop <id>
# run_rl.sh calls this itself on the node it runs on. On cluster WORKER nodes, start it by hand.
set -euo pipefail
cmd=$1; id=$2
dir=/workspace/runs/$id; mkdir -p "$dir"
pidf=$dir/.gpu_log_$(hostname).pid
case $cmd in
  start)
    out=$dir/gpu_$(hostname).csv
    [ -f "$out" ] || echo "timestamp,index,name,util_gpu,util_mem,mem_used_mib,power_w,sm_mhz" > "$out"
    nohup nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm \
      --format=csv,noheader,nounits -l 1 >> "$out" 2>/dev/null &
    echo $! > "$pidf"; echo "gpu log -> $out" ;;
  stop)
    [ -f "$pidf" ] && kill "$(cat "$pidf")" 2>/dev/null || true; rm -f "$pidf" ;;
  *) echo "usage: gpu_log.sh start|stop <id>"; exit 1 ;;
esac
