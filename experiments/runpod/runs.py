"""Run registry for the RunPod profiling campaign. Standalone (stdlib only): it is copied to the pod and
read by pod/nemo_cfg.py there, and imported by analyse.py locally.

One Run = one NeMo-RL GRPO launch. Fields are the knobs the campaign varies; everything else comes from
the base recipe YAML. None = leave the recipe's value.

    python runs.py list            # every run, by phase
    python runs.py show d8b        # one run as JSON
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from typing import Optional

# Base recipes (NeMo-RL v0.8.0). nemo_cfg.py finds them by file name under examples/configs/.
MOE_ASYNC = "grpo-qwen3-30ba3b-4n8g-async-1off.yaml"     # published: 111 s/step, 1917 tok/s/GPU (32x H100)
DENSE_ASYNC = "grpo-qwen3-32b-8n8g-async-1off.yaml"      # published: 150 s/step, 715 tok/s/GPU (64x H100)
LOWMEM = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
QUICK = "grpo_math_1B.yaml"                              # the quickstart config


@dataclass
class Run:
    id: str
    phase: str                    # E0 smoke | E1 single node | E2 multi-node | E3 GPU family
    model: str                    # HF model id
    recipe: str
    nodes: int = 1
    gpn: int = 8                  # GPUs per node used
    colocated: bool = False       # True only for the quickstart smoke test (not modelled)
    gen_gpus: int = 4             # generation GPUs in total (rest train)
    gen_tp: Optional[int] = None  # vLLM tensor parallel
    train_tp: Optional[int] = None
    train_pp: Optional[int] = None
    train_ep: Optional[int] = None
    act_ckpt: Optional[bool] = None
    train_mb: Optional[int] = None  # trainer micro-batch (sequences); None = recipe
    logprob_mb: Optional[int] = None  # log-prob micro-batch (sequences); None = recipe (4 in the perf recipes)
    prompts: Optional[int] = 64
    gens: Optional[int] = 32
    train_gbs: Optional[int] = 2048
    max_seq: Optional[int] = 4096
    max_age: int = 1              # async trajectory age (1 = one step off-policy)
    steps: int = 12               # steps 1-2 are discarded as warm-up
    er_guess: float = 3200        # E[R] for the pre-run plan only; compare uses the measured value
    gpu: str = "H100"
    env: dict = field(default_factory=dict)   # extra env vars for the launch (e.g. NCCL_IB_DISABLE)
    gen_precision: Optional[str] = None       # vLLM rollout precision ("fp8"); None = recipe (bf16)
    kv_dtype: Optional[str] = None            # vLLM KV cache dtype ("fp8"); None = recipe ("auto" = model dtype)
    train_precision: Optional[str] = None     # "fp8" = Megatron FP8 training (e4m3, blockwise, as NeMo's H100 FP8 recipe)
    extra: list = field(default_factory=list)  # raw NeMo overrides appended as given
    sync: bool = False            # non-colocated but synchronous GRPO (generate, then train); async otherwise
    max_min: Optional[int] = None             # hard time limit (min): the run is stopped and its data kept
    predict: bool = True          # False for smoke tests (no ModelSpec / colocated)
    published: Optional[dict] = None
    note: str = ""

    @property
    def gpus(self) -> int:
        return self.nodes * self.gpn

    @property
    def train_gpus(self) -> int:
        return self.gpus if self.colocated else self.gpus - self.gen_gpus


Q_OFFLOAD = ["policy.megatron_cfg.optimizer.optimizer_cpu_offload=true",
             "policy.megatron_cfg.optimizer.optimizer_offload_fraction=0.3",
             "policy.megatron_cfg.optimizer.overlap_cpu_optimizer_d2h_h2d=true"]

R = [
    # --- E0: smoke (1-2 GPUs). Debug the stack here, never on 8+ GPUs. -------------------------------------
    Run("e0a", "E0", "Qwen/Qwen2.5-1.5B", QUICK, gpn=1, colocated=True, gen_gpus=1, prompts=None, gens=None,
        train_gbs=None, max_seq=None, steps=5, predict=False, note="quickstart as shipped; checks logging"),
    Run("e0b", "E0", "Qwen/Qwen2.5-1.5B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, prompts=None, gens=None,
        train_gbs=None, max_seq=None, steps=5, predict=False,
        note="non-colocated async on 2 GPUs: checks the override keys used by every later run"),

    # --- E1: single node 8x H100 SXM ------------------------------------------------------------------------
    # Dense size sweep, 4 gen : 4 train, identical batch (64 x 32 = 2048 rollouts, 4k cap) -> stage scaling with N
    Run("d4b", "E1", "Qwen/Qwen3-4B", DENSE_ASYNC, gen_tp=1, train_tp=1, train_pp=1, note="dense sweep"),
    Run("d8b", "E1", "Qwen/Qwen3-8B", DENSE_ASYNC, gen_tp=1, train_tp=2, train_pp=1, note="dense sweep"),
    Run("d14b", "E1", "Qwen/Qwen3-14B", DENSE_ASYNC, gen_tp=1, train_tp=4, train_pp=1, logprob_mb=1, env=LOWMEM, act_ckpt=True,
        note="dense sweep; tightest trainer memory. OOM fallback: train_tp=2, train_pp=2"),
    # Split sweep on 4B (fits a trainer on 1-2 GPUs) -> measured step(split) vs the optimal-split solver
    Run("s4b-g2", "E1", "Qwen/Qwen3-4B", DENSE_ASYNC, gen_gpus=2, gen_tp=1, train_tp=1, train_pp=1, logprob_mb=1, env=LOWMEM,
        gens=30, train_gbs=1920,   # 6 trainer GPUs: the batch must split 6 ways (2048 doesn't); 64 x 30 = 1920
        note="split 2:6"),
    Run("s4b-g6", "E1", "Qwen/Qwen3-4B", DENSE_ASYNC, gen_gpus=6, gen_tp=1, train_tp=1, train_pp=1, logprob_mb=1, env=LOWMEM, note="split 6:2"),
    Run("s4b-g7", "E1", "Qwen/Qwen3-4B", DENSE_ASYNC, gen_gpus=7, gen_tp=1, train_tp=1, train_pp=1, logprob_mb=1, env=LOWMEM, act_ckpt=True,
        note="split 7:1; whole 4B trainer on one GPU (~60 GB before activations), so checkpointing on"),
    # Long-context leg: attention/KV quadratic terms, length tail. Smaller batch keeps the step ~5-10 min.
    Run("l8b", "E1", "Qwen/Qwen3-8B", DENSE_ASYNC, gen_tp=1, train_tp=2, train_pp=1, act_ckpt=True, logprob_mb=1, env=LOWMEM,
        prompts=32, gens=16, train_gbs=512, max_seq=16384, er_guess=8000, note="long context 16k"),

    # --- E2: multi-node (RunPod Instant Cluster) ------------------------------------------------------------
    # One 4-node cluster session. Runs with nodes < 4 use a subset of the Ray cluster (cluster.num_nodes).
    # 8 steps (6 steady): on session B's 4k runs the median of 5 steady steps was within 1.2% of 10; NeMo's
    # published table averages steps 3-8, so m30-4n matches its window exactly.
    Run("d8b-2n", "E2", "Qwen/Qwen3-8B", DENSE_ASYNC, nodes=2, gen_gpus=8, gen_tp=1, train_tp=2, train_pp=1,
        steps=8, max_min=90, note="d8b doubled: 1->2 node scaling, dense"),
    Run("m30-3n", "E2", "Qwen/Qwen3-30B-A3B", MOE_ASYNC, nodes=3, gen_gpus=8,
        steps=8, max_min=90, note="target recipe with HALF the generation pool (8 gen : the recipe's own 16-GPU EP8xPP2 trainer)"),
    Run("m30-4n", "E2", "Qwen/Qwen3-30B-A3B", MOE_ASYNC, nodes=4, gen_gpus=16,
        published=dict(t_step=111.0, tok_s_gpu=1917.0, g_avg=3199.0),
        steps=8, max_min=75, note="EXACT NeMo recipe: reproduce 111 s / 1917 tok/s/GPU"),
    Run("m30-4n-tcp", "E2", "Qwen/Qwen3-30B-A3B", MOE_ASYNC, nodes=4, gen_gpus=16, steps=6,
        env={"NCCL_IB_DISABLE": "1"}, max_min=60, note="m30-4n over TCP/ethernet: refit + all-reduce on a worse network"),
    Run("d32b-4n", "E2", "Qwen/Qwen3-32B", DENSE_ASYNC, nodes=4, gen_gpus=16,
        steps=8, max_min=150, note="dense sweep top point; NeMo recipe at half size (16 gen : 16 train)"),

    # --- O: overnight on the 2-GPU pod (1 generation GPU : 1 training GPU, async, quickstart recipe = DTensor
    # trainer). Small Qwen3 (thinking on by default in its chat template), so every step is cheap. --------------
    # Batch scaling: the per-step floor vs batch size (the latency wall that batch scaling breaks in feasibility)
    Run("o-b256", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=16, gens=16, train_gbs=256,
        max_seq=4096, er_guess=3000, max_min=60, note="batch 256: per-step floor vs batch"),
    Run("o-b1k", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=64, gens=16, train_gbs=1024,
        max_seq=4096, er_guess=3000, max_min=150, note="batch 1024 (reference point for the O runs)"),
    Run("o-b1k-fp8", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=64, gens=16, train_gbs=1024,
        max_seq=4096, er_guess=3000, gen_precision="fp8", max_min=150,
        note="o-b1k with FP8 rollout: does NeMo-RL's FP8 generation speed up the loop?"),
    Run("o-b4k", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=256, gens=16, train_gbs=4096,
        max_seq=4096, er_guess=3000, steps=6, max_min=240, note="batch 4096"),
    # Off-policy depth: rollout pipelining k_rollout = max_age (gap A-iii: is the extra lag a free speed-up?)
    Run("o-age2", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=64, gens=16, train_gbs=1024,
        max_seq=4096, max_age=2, er_guess=3000, max_min=150, note="o-b1k at max trajectory age 2"),
    Run("o-age4", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=64, gens=16, train_gbs=1024,
        max_seq=4096, max_age=4, er_guess=3000, max_min=150, note="o-b1k at max trajectory age 4"),
    # Long context: thinking at a 16k cap, the regime feasibility runs in
    Run("o-long", "O", "Qwen/Qwen3-1.7B", QUICK, gpn=2, gen_gpus=1, gen_tp=1, act_ckpt=True, train_mb=1, prompts=32, gens=16, train_gbs=512,
        max_seq=16384, er_guess=8000, steps=8, max_min=240, note="16k cap, thinking: long-context step + real E[R] distribution"),

    # --- K: second 2-GPU night. Rollout pipelining (k_rollout = max_age) and in-loop FP8 rollout. ------------
    # Session B's proven trainer path (Megatron perf recipe; whole 4B trainer on one GPU with checkpointing, as
    # s4b-g7), scaled to 1 generation GPU : 1 training GPU, 4k cap. Two regimes the model separates:
    #   ks*: 8 rollouts per step. Decode reads mostly weights and the generator has spare concurrency, as at the
    #        paper's headline (one sequence per engine), so the model predicts step ~ 1/k down to the trainer floor
    #        (11.5 -> 7.0 -> 4.8 -> 3.7 s at age 1/2/4/8).
    #   kb*: 256 rollouts per step. The generator is full (3+ waves), so the model predicts no gain (108 -> 106 s).
    # The FP8 pair repeats each regime with NeMo-RL's FP8 rollout: model 1.64x small batch, 1.14x large batch.
    # Also tests the age -> k mapping: NeMo starts batch w+1 as soon as weights w land, so age 1 may already
    # overlap two batches (k = age + 1 rather than age).
    *[Run(f"ks{k}", "K", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
          act_ckpt=True, logprob_mb=1, env=LOWMEM, prompts=1, gens=8, train_gbs=8, max_age=k,
          steps=40 if k == 8 else 30, max_min=45, note=f"small batch (8 rollouts), max age {k}")
      for k in (1, 2, 4, 8)],
    Run("ks1-fp8", "K", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
        act_ckpt=True, logprob_mb=1, env=LOWMEM, prompts=1, gens=8, train_gbs=8, max_age=1, steps=30, max_min=45,
        gen_precision="fp8", note="ks1 with FP8 rollout (weight-read-bound regime, as the paper's headline)"),
    *[Run(f"kb{k}", "K", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
          act_ckpt=True, logprob_mb=1, env=LOWMEM, prompts=16, gens=16, train_gbs=256, max_age=k, max_min=60,
          note=f"large batch (256 rollouts, generator full), max age {k}")
      for k in (1, 4)],
    Run("kb1-fp8", "K", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
        act_ckpt=True, logprob_mb=1, env=LOWMEM, prompts=16, gens=16, train_gbs=256, max_age=1, max_min=60,
        gen_precision="fp8", note="kb1 with FP8 rollout (KV-read-bound regime)"),
    # --- Q: full quantisation (FP8 rollout weights, FP8 KV cache, FP8 trainer). ----------------------------------
    # Memory: bf16 weights + fp32 master weights + Adam moments + grads put the whole 4B trainer at ~64 GB static
    # (kb1 peaked at 68 GB); FP8 training adds FP8 weight copies and ran out of memory at the first optimizer step.
    # Every Q run (bf16 included, so the comparisons stay like for like) offloads 30% of the optimizer state to the
    # CPU (~14 GB); qb-bf16 vs kb1 measures what the offload itself costs.
    # kb1's setup (256 rollouts/step, 4k cap, 1 gen : 1 train GPU), where both stages are substantial, so each
    # factor shows in its own stage's timing whichever stage binds. FP8 training is NeMo's H100 recipe
    # (grpo-deepseek-v3-64n8g-fp8-async-1off.yaml): e4m3, blockwise scaling, bf16 master weights, FP32 block scales.
    # NeMo-RL v0.8.0 refuses an FP8 KV cache with async rollouts ("Async rollouts is not supported with kv cache
    # fp8 enabled"), so: qb-* = async, weights x trainer; qs-* = synchronous (generate, then train; no overlap),
    # where the FP8 KV cache is allowed: bf16 vs weights+trainer vs all three. The KV factor on its own, and with FP8
    # weights, is also measured in vLLM directly (latency_sweep.sh natural:4096 configs, the same batch shape).
    *[Run(f"q{mode}-{tag}", "Q", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
          act_ckpt=True, logprob_mb=1, env={**LOWMEM, **({"NVTE_FP8_BLOCK_SCALING_FP32_SCALES": "1"} if t8 else {})},
          prompts=16, gens=16, train_gbs=256, max_age=1, sync=mode == "s", steps=12 if mode == "b" else 8,
          max_min=60, gen_precision="fp8" if w8 else None, kv_dtype="fp8" if kv8 else None,
          train_precision="fp8" if t8 else None,
          extra=Q_OFFLOAD + (["++policy.megatron_cfg.env_vars={NVTE_FP8_BLOCK_SCALING_FP32_SCALES:'1'}"] if t8 else []),
          note=f"full quantisation, {'async' if mode == 'b' else 'sync'}: {tag}")
      for mode, tag, w8, kv8, t8 in (("b", "bf16", 0, 0, 0), ("b", "w8", 1, 0, 0), ("b", "t8", 0, 0, 1),
                                     ("b", "w8t8", 1, 0, 1),
                                     ("s", "bf16", 0, 0, 0), ("s", "w8t8", 1, 0, 1), ("s", "all8", 1, 1, 1))],
    Run("ks1-r", "K", "Qwen/Qwen3-4B", DENSE_ASYNC, gpn=2, gen_gpus=1, gen_tp=1, train_tp=1, train_pp=1,
        act_ckpt=True, logprob_mb=1, env=LOWMEM, prompts=1, gens=8, train_gbs=8, max_age=1, steps=30, max_min=45,
        note="ks1 repeated last in the queue: run-to-run noise for the K comparisons"),

    # --- E3 (optional): GPU family ---------------------------------------------------------------------------
    Run("d8b-h200", "E3", "Qwen/Qwen3-8B", DENSE_ASYNC, gen_tp=1, train_tp=2, train_pp=1, gpu="H200",
        note="d8b on H200: HBM-bandwidth scaling"),
]
RUNS = {r.id: r for r in R}
assert len(RUNS) == len(R), "duplicate run id"


def get(run_id: str) -> Run:
    try:
        return RUNS[run_id]
    except KeyError:
        sys.exit(f"unknown run {run_id!r}; known: {', '.join(RUNS)}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "show":
        print(json.dumps(asdict(get(sys.argv[2])), indent=1))
    else:
        for r in R:
            print(f"{r.phase}  {r.id:<11} {r.gpu} {r.nodes}x{r.gpn}  gen {r.gen_gpus:>2}  {r.model:<20}  {r.note}")
