# Session C log (2026-12-17): what broke, what was fixed, current state

Read this before giving any further cluster instructions.

## Cluster state
- 4 nodes, 32x H100, Instant Cluster, shared network volume at /workspace (expanded to ~650 GB; was 100% full once).
- **Head = node-3** (10.65.0.5, started first). Workers: node-0, node-1, node-2. **Latency agent = node-2.**
- Ray: head started with `ray_cluster.sh head`; workers joined. `ray status` lists a dead 5th node (node-2's
  pre-rejoin entry): harmless, but NeMo's GPU monitor spams `Error fetching metrics from 10.65.0.4:40679`. Ignore.
- Models downloaded (hf/hub). Megatron conversions in /workspace/hf/nemo_rl/Qwen/: Qwen3-30B-A3B (complete,
  run_config.yaml present), Qwen3-8B (from session B), Qwen3-32B (pre-conversion via a short d32b-4n run was
  planned; check `iter_0000000/run_config.yaml` exists).
- Lines appended by hand to /workspace/runpod.env (shared, persist; a bootstrap.sh rerun would DROP them and
  RAY_ADDRESS):
  `export NCCL_COLLNET_ENABLE=0 NCCL_IGNORE_COLLNET_MISMATCH=1` and `export CUDA_HOME=<container value> CUDA_PATH=...`

## Failures hit, in order, and fixes
1. **Disk quota exceeded** (volume full: hf/ was 451 GB incl. old session A/B models). Fix: volume expanded.
2. **NCCL abort in Megatron init**: "Detected mixed local CollNet device counts across ranks (min 7, max 8)".
   Fix: NCCL_COLLNET_ENABLE=0, NCCL_IGNORE_COLLNET_MISMATCH=1 (head env; NeMo passes the head's whole env to all
   workers via runtime_env). Repo: added to ray_cluster.sh head block.
3. **Megatron checkpoint conversion race**: "Pretrained run config not found ... iter_0000000/run_config.yaml on
   rank=8". Rank 0 converts HF->Megatron onto the shared volume; other node's ranks look before it's there. A retry
   works once the conversion exists. Fix: pre-convert each model with a short single run before the queue.
4. **DeepEP JIT compile failure** at first MoE trainer forward: nvcc command had `/bin/nvcc -I/include -L/lib64`
   (CUDA_HOME empty in SSH shells). Fix: export CUDA_HOME from /proc/1/environ into runpod.env. Repo: bootstrap.sh
   now imports CUDA_HOME/CUDA_PATH.
5. **cluster_night.sh deadline timer fired on Ctrl-C** (twice, two different mechanisms). Fixed: timer is a
   30-s polling loop that exits when the main script is gone (`kill -0 "$me"`); trap kills the timer subshell.
   Uploaded to the pod.
6. cluster_progress.sh showed stale state after relaunches. Fixed (uses the latest launch only). Uploaded.
7. cluster_agent.sh hung on `wait` after LATENCY_STOP (found in local dry run). Fixed before upload.

## Verified working
- Single m30-4n test run completed step 1 across all 4 nodes: step 208 s (training 130 s, ref+policy logprobs
  74 s, exposed generation 2 s, refit 0.5 s), gen ~2,060 tok/s/GPU, mean 3,219 tokens/sample, reward 0.58.
  Trainer-bound in step 1 (includes DeepEP JIT warm-up); published 111 s, model 96 s (rollout-bound). Judge on
  steps 3-8.
- NET/IB confirmed. NeMo env pass-through confirmed (`env_vars = dict(os.environ)`), so m30-4n-tcp is valid.

## Relaunch procedure (clean)
1. Head: no run_grpo.py running; `ray_cluster.sh status` shows 0.0/32.0 GPU.
2. Workers: `pkill -f "nvidia-smi --query-gpu=timestamp"` (agents' GPU loggers survive Ctrl-C).
3. Head: `rm -f /workspace/runs/{m30-4n,d32b-4n,m30-4n-tcp,m30-3n,d8b-2n}/gpu_node-[012].csv
   /workspace/runpod/cluster/{SHUTDOWN,LATENCY_STOP,PHASE2,DEADLINE}` (BEFORE starting agents).
4. Agents: node-2 `cluster_agent.sh latency`; node-0, node-1 `cluster_agent.sh`.
5. Head: `source /workspace/runpod.env && bash /workspace/runpod/pod/cluster_night.sh`.
6. Monitor: `watch -n 30 bash /workspace/runpod/pod/cluster_progress.sh`; per-step log on head:
   tail -f the latest /workspace/runs/*/stdout.log filtered for `Step [0-9]+/|Total step time|...`.
Stopping: Ctrl-C the queue on the head is safe (nothing terminates); then redo steps 1-5.

## Still untested
- `runpodctl remove pod` actually ending cluster billing: check the RunPod console ~4 h after launch.
- Latency sweep on node-2 (vLLM offline, TP4/TP8, 72B) has never run on this cluster.
