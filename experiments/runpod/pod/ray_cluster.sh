#!/usr/bin/env bash
# Join the nodes of a RunPod Instant Cluster into one Ray cluster (NeMo-RL schedules its workers through Ray).
#   node 0:        bash ray_cluster.sh head
#   other nodes:   bash ray_cluster.sh worker <head-ip printed by the head command>
#   any node:      bash ray_cluster.sh status     |   bash ray_cluster.sh stop
# Inter-node traffic must use the fast interface (ens1...), never eth0 (internet only).
set -uo pipefail
source /workspace/runpod.env
cd "$NEMO_DIR"
IFACE=${IFACE:-ens1}
ip_of() { ip -4 addr show "$IFACE" 2>/dev/null | awk '/inet /{print $2}' | cut -d/ -f1; }
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-$IFACE} GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$IFACE}
case ${1:-} in
  head)
    HEAD=$(ip_of); [ -z "$HEAD" ] && { echo "no IPv4 on $IFACE; set IFACE= (see 'ip -4 addr')"; exit 1; }
    uv run ray start --head --port=6379 --node-ip-address="$HEAD" --num-gpus="$(nvidia-smi -L | wc -l)"
    # the launch on the head connects to this cluster instead of starting its own
    grep -q RAY_ADDRESS /workspace/runpod.env || cat >> /workspace/runpod.env <<EOF
export RAY_ADDRESS=$HEAD:6379
export NCCL_SOCKET_IFNAME=$IFACE
export GLOO_SOCKET_IFNAME=$IFACE
# NCCL 2.30 aborts the trainer's init on RunPod clusters ("mixed local CollNet device counts across ranks
# (min 7, max 8)"); CollNet (in-switch reduction) isn't used, so turn it and the check off
export NCCL_COLLNET_ENABLE=0
export NCCL_IGNORE_COLLNET_MISMATCH=1
EOF
    echo; echo "HEAD IP: $HEAD   -> on every other node:  bash $RUNPOD_DIR/pod/ray_cluster.sh worker $HEAD" ;;
  worker)
    uv run ray start --address="${2:?head ip}:6379" --node-ip-address="$(ip_of)" --num-gpus="$(nvidia-smi -L | wc -l)" ;;
  status)
    uv run ray status ;;
  stop)
    uv run ray stop --force ;;
  *) echo "usage: ray_cluster.sh head | worker <head-ip> | status | stop"; exit 1 ;;
esac
