"""Anchors added in the 2026-12 evidence sweep. Every published number is quoted, with its location, in
validation/REPORT.md (audit box); inputs marked ASSUMED are not published.

Full-step anchors
  OLMo 3 Think RL, 32B and 7B (arXiv 2512.13961: Table 49, Sec. 4.4.3, footnote 41, Sec. 2 runtime breakdown)
  Tulu 3 405B RLVR (arXiv 2411.15124: Sec. 8.1 and Table 35) -- per-stage times only
Component anchors (single stage)
  decode at concurrency 1: NVIDIA TRT-LLM blogs (Llama 3.1 405B / 70B on 8x H200, TP8, FP8)
  weight broadcast: INTELLECT-2, AuroraRL, Tulu 3, checkpoint-engine / Perplexity / LMSYS (in-cluster)
"""
from __future__ import annotations


from specs import ModelSpec, Scenario, RLSpec, AlgoSpec, HWSpec, NetSpec, VerifySpec
from feasibility.models import MODELS
from feasibility.hardware import node_hw

# HF config.json (allenai/Olmo-3-32B-Think, allenai/Olmo-3-7B-Think). Non-embedding params from the config:
#   32B: 64 x [5120*(40+8+8+40)*128 + 3*5120*27648] = 31.2e9;  + 2*5120*100278 embeddings = 32.2e9
#    7B: 32 x [4*4096^2 + 3*4096*11008]             =  6.48e9; + 2*4096*100278             =  7.30e9
# NOT modelled: 3 of every 4 layers use 4,096-token sliding-window attention, so the model over-counts KV
# reads at 15-32K context (its rollout is slower than an SWA-aware one, i.e. errors here are understated).
OLMO3_32B = ModelSpec(name="OLMo-3-32B (dense)", is_moe=False, p_total=32.2e9, p_active=31.2e9,
                      d_model=5120, n_layers=64, n_q_heads=40, n_kv_heads=8, head_dim=128, vocab=100278)
OLMO3_7B = ModelSpec(name="OLMo-3-7B (dense)", is_moe=False, p_total=7.30e9, p_active=6.48e9,
                     d_model=4096, n_layers=32, n_q_heads=32, n_kv_heads=32, head_dim=128, vocab=100278)

OLMO_MEAN_GEN = 14628.0   # "mean generation length of 14628 and a maximum of 32K" (Sec. 4.4.3; model not named)
OLMO_PROMPT = 1000        # ASSUMED (Table 49 gives only the 2,048 cap)


def _olmo(m, prompts, learner_gpus, actor_gpus, actor_tp, max_async, steps, published):
    return Scenario(
        name=f"OLMo 3 Think RL {m.name}",
        model=m,
        rl=RLSpec(prompts_per_batch=prompts, responses_per_prompt=8, prompt_len=OLMO_PROMPT,
                  response_len_mean=OLMO_MEAN_GEN, response_len_cv=0.6,           # cv ASSUMED
                  max_response_len=32768, n_steps_override=steps, oversample_override=1.0),
        # Minibatches 1 (Table 49); truncated importance sampling against vLLM logprobs -> no old-policy forward.
        algo=AlgoSpec(recomp_act=1, recomp_old=0, opt_steps=1, seqs_per_micro_per_gpu=1.0,
                      k_broadcast=1, k_rollout=max_async, staleness=max_async),   # continuous batching + in-flight updates
        train_hw=HWSpec(f"{learner_gpus} H100 learner (DeepSpeed)", n_nodes=learner_gpus // 8, gpus_per_node=8,
                        mfu=0.40, penalty_para=1.0, n_shard=learner_gpus, **node_hw("H100")),
        inf_hw=HWSpec(f"{actor_gpus} H100 actors (vLLM TP{actor_tp})", n_nodes=actor_gpus // actor_tp,
                      gpus_per_node=actor_tp, mfu=0.30, bw_eff=0.85, **node_hw("H100", actor_tp)),
        net=NetSpec(bandwidth=400e9, latency=0.1),
        verify=VerifySpec(mode="rule", seconds_per_rollout=0.05, n_verifier_workers=512),
        notes="Learner idle 75% of the time (32B); TIS; active sampling; continuous batching; in-flight updates.",
        published=published)


def olmo3_32b():
    """Table 49 '32B Think RL': 750 steps, 128 prompts x 8, response 32,768, 64 learner + 160 actor GPUs,
    8 GPUs per actor (TP), max asynchrony 8. Sec. 2: 'The final RL runs for the initial Olmo 3 Think 32B spanned
    approximately 5 days with at least a day of training time lost' -> 4-5 days / 750 steps = 461-576 s/step.
    Footnote 41's '1000 seconds' per step is for an unnamed run and describes 'batched completion generation';
    it matches the 7B's first-infrastructure run (15 days / 1,400 steps = 926 s), so it is NOT used as the 32B value."""
    return _olmo(OLMO3_32B, 128, 64, 160, 8, 8, 750,
                 dict(t_step=518.0, t_step_lo=461.0, t_step_hi=576.0, t_step_footnote41=1000.0))


def olmo3_7b():
    """Table 49 '7B Think RL': 1,400 steps, 64 prompts x 8, 16 learner + 56 actor GPUs (TP1), max asynchrony 1.
    Sec. 4.4.2: re-run 'with our newer infrastructure, achieving similar performance in just 6 days of
    training' -> <= 6 days / 1,400 steps = 370 s/step (upper bound; mean generation length not given per model)."""
    return _olmo(OLMO3_7B, 64, 16, 56, 1, 1, 1400, dict(t_step=370.0))


TULU_PROMPT = 526                  # see tulu3_405b docstring
TULU_PROMPT_RANGE = (150, 434, 526, 578)   # 150 ~ shared few-shot prefix cached


def tulu3_405b():
    """Sec. 8.1: 256 GPUs; 'vLLM with 16-way tensor parallelism, while utilizing the remaining 240 GPUs for
    training'; 'Inference typically takes ~550 seconds, weight transfer takes ~25 seconds, and training takes
    ~1,500 seconds'; 8B value model. Table 35: effective batch 1,856, response length 1,024, PPO update
    iterations 1, minibatches 1, KL 0.05. 75 RLVR steps; Sec. 6.3: 46 h on 256 GPUs (2,208 s/step incl. restarts).
    Sec. 8.1: 'for Tulu 3 405B RLVR we only used the MATH train set' (allenai/RLVR-MATH, 7,500 prompts). Its
    user turns embed the 4-shot worked-example prefix: 1,734 characters on average over 400 rows at offsets
    0/2,500/5,000/7,000 (HF datasets-server, 2026-12-09) = 434-578 tokens at 4.0-3.0 characters per token
    (no Llama tokenizer to hand) -> 526 central, TULU_PROMPT_RANGE for the sensitivity. If vLLM prefix caching
    was on, the shared prefix is nearly free and the effective prompt is ~100-200 tokens.
    E[R] 400 is ASSUMED (read off Fig. 25, not stated in text)."""
    m = MODELS["Llama3-405B"]
    return Scenario(
        name="Tulu 3 405B RLVR (PPO, 240 train + 1x TP16 vLLM)",
        model=m,
        rl=RLSpec(prompts_per_batch=1856, responses_per_prompt=1, prompt_len=TULU_PROMPT, response_len_mean=400.0,
                  response_len_cv=0.5, max_response_len=1024, n_steps_override=75, oversample_override=1.0),
        algo=AlgoSpec(recomp_act=1, recomp_old=1, opt_steps=1, seqs_per_micro_per_gpu=1.0, k_broadcast=1),
        train_hw=HWSpec("240 H100 (DeepSpeed ZeRO-3)", n_nodes=30, gpus_per_node=8, mfu=0.30, penalty_para=1.0,
                        n_shard=240, **node_hw("H100")),
        inf_hw=HWSpec("1x vLLM TP16 (16 H100)", n_nodes=1, gpus_per_node=16, mfu=0.30, bw_eff=0.85,
                      **node_hw("H100", 16)),
        net=NetSpec(bandwidth=400e9, latency=0.1),
        verify=VerifySpec(mode="rule", seconds_per_rollout=0.01, n_verifier_workers=512),
        notes="Stage anchors: inference ~550 s, weight transfer ~25 s, training ~1,500 s (value model not modelled).",
        published=dict(t_rollout=550.0, t_broadcast=25.0, t_update=1500.0, t_step_wallclock=46 * 3600 / 75))


# ------------------------------------------------------------------ component anchors
# Single-stream decode (concurrency 1), all FP8 on one 8x H200 HGX, TP8, TensorRT-LLM.
#   405B: 56 tok/s -- 'Boosting Llama 3.1 405B Throughput by Another 1.5x...' Table 1 (minimum latency,
#         concurrency 1, ISL:OSL 2048:128, internal TRT-LLM v0.14a); same 56 in the Medusa post (BS=1).
#   70B: 184 tok/s -- Medusa post, Fig. 2 alt text (BS=1, MT-Bench coding; lengths not given -> 512:256 ASSUMED).
DECODE_ANCHORS = [
    dict(name="Llama 3.1 405B, 8x H200 TP8 FP8, BS1", model="Llama3-405B", gpu="H200", tp=8, prompt=2048, out=128, pub=56.0),
    dict(name="Llama 3.1 70B,  8x H200 TP8 FP8, BS1", model="Llama3-70B", gpu="H200", tp=8, prompt=512, out=256, pub=184.0),
]

# Weight broadcast. bytes, seconds, nominal link (bytes/s or None), where.
BROADCAST_ANCHORS = [
    dict(name="INTELLECT-2 SHARDCAST, QwQ-32B (WAN, mean)", bytes=62e9, t=14 * 60, link=None,
         src="arXiv 2505.07291 Sec. 4.2: 62 GB over 14 min, ~590 Mb/s"),
    dict(name="AuroraRL Qwen3-8B full weights, 10 Gbps (tc)", bytes=15.6e9, t=17.3, link=10e9 / 8,
         src="arXiv 2602.11456 Sec. 6.6/Fig. 14; 15.6 GB from Sec. 6.3"),
    dict(name="AuroraRL Qwen3-8B full weights, 250 Mbps (tc)", bytes=15.6e9, t=566.0, link=250e6 / 8,
         src="arXiv 2602.11456 Sec. 6.6/Fig. 14"),
    dict(name="Tulu 3 405B NCCL broadcast to 1x TP16 vLLM", bytes=2 * 405e9, t=25.0, link=None,
         src="arXiv 2411.15124 Sec. 8.1 (~25 s)"),
    dict(name="Perplexity Kimi-K2 1T, 256 train -> 128 inf GPUs (FP8 dest)", bytes=1.0e12, t=1.3, link=None,
         src="perplexity.ai blog 2025-09-24"),
    dict(name="LMSYS Kimi-K2 FP8 1T, H100+IB, NCCL broadcast", bytes=1.0e12, t=53.3, link=None,
         src="lmsys.org 2026-04-29 table"),
    dict(name="LMSYS Kimi-K2 FP8 1T, H100+IB, RDMA P2P", bytes=1.0e12, t=7.2, link=None,
         src="lmsys.org 2026-04-29 table"),
    dict(name="checkpoint-engine Kimi-K2 FP8, 256x H20 (16x TP16)", bytes=1.0e12, t=16.04, link=None,
         src="MoonshotAI/checkpoint-engine README (broadcast)"),
]


def decode_scenario(a):
    """One sequence on one TP group: model per-token decode time = weight + KV read / pooled HBM bandwidth."""
    m = MODELS[a["model"]]
    return Scenario(
        name=a["name"], model=m,
        rl=RLSpec(prompts_per_batch=1, responses_per_prompt=1, prompt_len=a["prompt"], response_len_mean=float(a["out"]),
                  response_len_cv=0.0, max_response_len=a["out"], oversample_override=1.0),
        algo=AlgoSpec(b_weights_inf=1.0, tput_mult_inf=2.0, b_kv=1.0),
        train_hw=HWSpec("n/a", n_nodes=1, gpus_per_node=8, mfu=0.4, n_shard=8, **node_hw("H200")),
        inf_hw=HWSpec("TP group", n_nodes=1, gpus_per_node=a["tp"], mfu=0.3, bw_eff=0.85, **node_hw(a["gpu"], a["tp"])),
        net=NetSpec(bandwidth=400e9), verify=VerifySpec(mode="rule", seconds_per_rollout=0.0, n_verifier_workers=1),
        notes="", published={})
