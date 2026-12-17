#!/usr/bin/env bash
# Run once on every new pod:  bash /workspace/runpod/pod/bootstrap.sh
# Checks the GPUs and volume, finds NeMo-RL and vLLM, and writes /workspace/runpod.env (sourced by the other scripts).
set -uo pipefail
ENVF=/workspace/runpod.env
# SSH sessions don't inherit the container's env (template vars + RunPod secrets live on PID 1): import them.
# CUDA_HOME: DeepEP (MoE expert-parallel kernels) JIT-compiles with $CUDA_HOME/bin/nvcc and fails without it
IMPORT_ENV='eval "$(tr "\0" "\n" < /proc/1/environ 2>/dev/null | grep -E "^(HF_TOKEN|WANDB_API_KEY|HF_HOME|RUNPOD_POD_ID|RUNPOD_API_KEY|CUDA_HOME|CUDA_PATH)=" | sed "s/^/export /")"'
eval "$IMPORT_ENV"
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [WARN] $*"; }

echo "== GPUs"
nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv,noheader | sed 's/^/  /'
NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
case "$NAME" in
  *PCIe*|*NVL*) warn "$NAME is not SXM: no NVLink between GPUs. Terminate and redeploy as H100 SXM." ;;
  *) ok "$NAME" ;;
esac
nvidia-smi topo -m 2>/dev/null | head -12 | sed 's/^/  /'

echo "== Volume"
mountpoint -q /workspace && ok "/workspace is a mounted volume ($(df -h /workspace | awk 'NR==2{print $4}') free)" \
  || warn "/workspace is NOT a separate volume: results vanish when the pod is terminated"
mkdir -p /workspace/runs /workspace/hf
# tmux mouse scrolling (persists in ~/.tmux.conf; applied live if a tmux server is running)
grep -qs "mouse on" ~/.tmux.conf || echo "set -g mouse on" >> ~/.tmux.conf
tmux set -g mouse on 2>/dev/null || true
# NeMo-RL's container ships its Ray worker venvs prebuilt against the image's own uv cache. Pointing UV_CACHE_DIR
# elsewhere makes `uv run --locked` rebuild them from source (deep-ep CUDA compile, fails / takes ~20 min).
case "${UV_CACHE_DIR:-}" in
  /workspace*) warn "UV_CACHE_DIR=$UV_CACHE_DIR: remove it from the RunPod template (it breaks NeMo-RL's prebuilt venvs); unset here" ;;
esac

echo "== Secrets"
[ -n "${HF_TOKEN:-}" ] && ok "HF_TOKEN set" || warn "HF_TOKEN not set (fine for Qwen, needed for gated models)"
[ -n "${WANDB_API_KEY:-}" ] && ok "WANDB_API_KEY set (runs also log to W&B)" || warn "WANDB_API_KEY not set: TensorBoard only"

echo "== NeMo-RL"
NEMO_DIR=${NEMO_DIR:-}
if [ -z "$NEMO_DIR" ]; then
  for d in /opt/nemo-rl /opt/NeMo-RL /opt/RL /workspace/RL /workspace/nemo-rl /root/RL; do
    [ -f "$d/examples/run_grpo.py" ] && NEMO_DIR=$d && break
  done
fi
if [ -z "$NEMO_DIR" ]; then
  hit=$(find /opt /root /usr/local -name run_grpo.py -path "*examples*" -print 2>/dev/null | head -1)
  [ -n "$hit" ] && NEMO_DIR=$(dirname "$(dirname "$hit")")
fi
if [ -n "$NEMO_DIR" ]; then
  ok "NEMO_DIR=$NEMO_DIR  (commit $(git -C "$NEMO_DIR" rev-parse --short HEAD 2>/dev/null || echo '?'))"
else
  warn "NeMo-RL not found. Fallback: git clone --recursive https://github.com/NVIDIA-NeMo/RL /workspace/RL"
fi

echo "== vLLM CLI (for the decode sweep)"
VLLM_BIN=$(command -v vllm || true)
[ -z "$VLLM_BIN" ] && VLLM_BIN=$(find /opt /root /usr/local -type f -name vllm -path "*/bin/*" -print 2>/dev/null | head -1)
[ -z "$VLLM_BIN" ] && [ -x /workspace/vllm-venv/bin/vllm ] && VLLM_BIN=/workspace/vllm-venv/bin/vllm
[ -n "$VLLM_BIN" ] && ok "VLLM_BIN=$VLLM_BIN ($("$VLLM_BIN" --version 2>/dev/null | tail -1))" \
  || warn "no vllm CLI; decode_sweep.sh will offer to install one into /workspace/vllm-venv"

echo "== Inter-node network (clusters only)"
if ip -4 addr show ens1 >/dev/null 2>&1; then
  ok "ens1 $(ip -4 addr show ens1 | awk '/inet /{print $2}')  NCCL_IB_HCA=${NCCL_IB_HCA:-unset}"
  ls /dev/infiniband 2>/dev/null | head -3 | sed 's/^/  /'
else
  echo "  single pod (no ens1)"
fi

cat > "$ENVF" <<EOF
$IMPORT_ENV
export NEMO_DIR=$NEMO_DIR
export ENTRY=examples/run_grpo.py
export VLLM_BIN=$VLLM_BIN
export RUNPOD_DIR=/workspace/runpod
export HF_HOME=\${HF_HOME:-/workspace/hf}
unset UV_CACHE_DIR   # keep the image default: its prebuilt worker venvs depend on it
EOF
echo "== wrote $ENVF"
