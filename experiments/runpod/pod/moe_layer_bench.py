"""Where does MoE training lose efficiency? A few Qwen3-30B-A3B layers (full width, Megatron-Core + Transformer
Engine, as NeMo-RL's Megatron trainer builds them) on one GPU, against a dense control with the same active FLOPs.

Session C: NeMo's Qwen3-30B-A3B trainer ran at ~0.16 of peak on the forward-only log-prob pass and ~0.12 on
training, against ~0.38 / ~0.34 for dense 32B. This splits one layer's time into attention, router, expert GEMMs
and the rest of the MoE layer (permute / dispatch / combine), and the whole step into kernel classes, so the loss can
be pinned on one of: small expert GEMMs, token permutation, routing, or GPU idle time (host syncs, launches).

    python moe_layer_bench.py --mode moe   --batch 1 --out moe_b1.json
    python moe_layer_bench.py --mode dense --batch 1 --out dense_b1.json

--batch = sequences of --seq tokens per micro-batch. Tokens per expert scale with it: one GPU holding all 128
experts sees T x 8 / 128 = T/16 tokens per expert; the real EP8 trainer sees ~8x more per local expert, so
--batch 8 matches its expert GEMM shapes at a 4k sequence.
Dense control: SwiGLU MLP of width 8 x 768 = 6144, the same FLOPs as 8 active experts of width 768.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import time
from collections import defaultdict

import torch
import torch.distributed as dist
import torch.nn.functional as F

PEAK = 989.4e12                       # H100 SXM dense bf16
# Layer shapes (HF configs). --arch picks one; the functions below read these module globals.
#   q30:  Qwen3-30B-A3B     hidden 2048, 32 q / 4 kv heads, 128 experts (top 8) of width 768
#   q235: Qwen3-235B-A22B   hidden 4096, 64 q / 4 kv heads, 128 experts (top 8) of width 1536
#   dsv3: DeepSeek-V3       hidden 7168, 256 experts (top 8) of width 2048 + one shared expert of width 2048.
#         Its multi-latent attention is approximated by GQA with 128 heads of 128 and 8 kv heads (~1.3x MLA's
#         projection FLOPs, counted as run); the question here is the MoE overhead, not attention.
ARCHS = {"q30":  dict(H=2048, NQ=32, NKV=4, HD=128, E=128, TOPK=8, FFN_E=768, SHARED=0),
         "q235": dict(H=4096, NQ=64, NKV=4, HD=128, E=128, TOPK=8, FFN_E=1536, SHARED=0),
         "dsv3": dict(H=7168, NQ=128, NKV=8, HD=128, E=256, TOPK=8, FFN_E=2048, SHARED=2048),
         # Dense layers (--mode dense only; MLP width = FFN_E), for FP8 training speed-up vs width:
         #   q4b: Qwen3-4B (the session K/Q RL model); q32b: Qwen3-32B; l70b: Llama 3.1 70B;
         #   l405tp8: one tensor-parallel-8 rank of Llama 3.1 405B (128/8 q heads, 8/8 kv heads, MLP 53248/8)
         "q4b":     dict(H=2560, NQ=32, NKV=8, HD=128, E=0, TOPK=1, FFN_E=9728, SHARED=0),
         "q32b":    dict(H=5120, NQ=64, NKV=8, HD=128, E=0, TOPK=1, FFN_E=25600, SHARED=0),
         "l70b":    dict(H=8192, NQ=64, NKV=8, HD=128, E=0, TOPK=1, FFN_E=28672, SHARED=0),
         "l405tp8": dict(H=16384, NQ=16, NKV=1, HD=128, E=0, TOPK=1, FFN_E=6656, SHARED=0)}
H, NQ, NKV, HD, E, TOPK, FFN_E, SHARED = 2048, 32, 4, 128, 128, 8, 768, 0     # Qwen3-30B-A3B


def set_arch(name):
    global H, NQ, NKV, HD, E, TOPK, FFN_E, SHARED
    c = ARCHS[name]
    H, NQ, NKV, HD, E, TOPK, FFN_E, SHARED = (c[k] for k in ("H", "NQ", "NKV", "HD", "E", "TOPK", "FFN_E", "SHARED"))


# moe16: one expert-parallel rank's slice: 16 local experts, each token still uses TOPK of them. Same FLOPs per
# token, and ~T/2 tokens per local expert as on one rank of the real run (Qwen3 at EP8: 128/8; DeepSeek-V3 at
# EP16: 256/16). --local-experts changes the slice.
def n_exp(a):
    return a.local_experts if a.mode == "moe16" else E


def init(graph=False):
    for k, v in (("MASTER_ADDR", "127.0.0.1"), ("MASTER_PORT", "29517"), ("RANK", "0"), ("WORLD_SIZE", "1"),
                 ("LOCAL_RANK", "0")):
        os.environ.setdefault(k, v)
    if os.environ["WORLD_SIZE"] == "1":                 # one process: no network interface needed
        for k in ("GLOO_SOCKET_IFNAME", "NCCL_SOCKET_IFNAME"):
            os.environ.pop(k, None)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    from megatron.core import parallel_state as ps
    ps.initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                                 expert_model_parallel_size=int(os.environ["WORLD_SIZE"]))
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    kw = {}
    if graph:   # Megatron's default RNG tracker swaps generator states, which CUDA-graph capture forbids
        import inspect
        sig = inspect.signature(model_parallel_cuda_manual_seed).parameters
        kw = {k: True for k in ("use_cudagraphable_rng", "te_rng_tracker") if k in sig}
        print(f"  graph mode: RNG tracker options {kw or 'none available'}", flush=True)
    model_parallel_cuda_manual_seed(0, **kw)


def build(a):
    from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
    from megatron.core.transformer.transformer_block import TransformerBlock
    from megatron.core.transformer.transformer_config import TransformerConfig
    moe = a.mode.startswith("moe")
    kw = dict(num_layers=a.layers, hidden_size=H, num_attention_heads=NQ, num_query_groups=NKV, kv_channels=HD,
              ffn_hidden_size=TOPK * FFN_E + SHARED, normalization="RMSNorm", layernorm_epsilon=1e-6, qk_layernorm=True,
              gated_linear_unit=True, activation_func=F.silu, add_bias_linear=False, add_qkv_bias=False,
              hidden_dropout=0.0, attention_dropout=0.0, bf16=True, params_dtype=torch.bfloat16,
              bias_activation_fusion=True, apply_rope_fusion=True, gradient_accumulation_fusion=False,
              sequence_parallel=False)
    if moe:
        kw.update(num_moe_experts=n_exp(a), moe_router_topk=TOPK, moe_ffn_hidden_size=FFN_E, moe_grouped_gemm=True,
                  moe_token_dispatcher_type=a.dispatcher, moe_router_load_balancing_type=a.lb,
                  moe_aux_loss_coeff=1e-3 if a.lb != "none" else 0.0, moe_permute_fusion=a.permute_fusion)
        if SHARED:
            kw.update(moe_shared_expert_intermediate_size=SHARED)
        if a.capacity > 0:   # fixed-capacity experts, padded: shapes known on the host, so no device-to-host sync
            kw.update(moe_expert_capacity_factor=a.capacity, moe_pad_expert_input_to_capacity=True,
                      moe_token_drop_policy="probs")
    if a.fp8 != "none":      # Transformer Engine FP8 GEMMs; Megatron enters the FP8 context per layer
        kw.update(fp8="e4m3", fp8_recipe=a.fp8, fp8_param=False)
    names = {f.name for f in dataclasses.fields(TransformerConfig)}
    dropped = sorted(k for k in kw if k not in names)
    if dropped:
        print(f"  note: this Megatron-Core has no {dropped}; left at defaults", flush=True)
    cfg = TransformerConfig(**{k: v for k, v in kw.items() if k in names})
    spec = get_gpt_layer_with_transformer_engine_spec(num_experts=n_exp(a) if moe else None, moe_grouped_gemm=moe,
                                                      qk_layernorm=True)
    block = TransformerBlock(cfg, spec, post_layer_norm=False).cuda()
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    rope = RotaryEmbedding(kv_channels=HD, rotary_percent=1.0, rotary_base=1_000_000)
    emb = rope(a.seq).cuda()
    return block, emb, cfg


def flops_per_token_layer(a):
    """Forward FLOPs per token per layer (training = 3x). Causal attention averages S/2 keys per query."""
    attn_lin = 2 * (H * (NQ * HD + 2 * NKV * HD) + NQ * HD * H)
    attn_core = 2 * 2 * NQ * HD * (a.seq / 2)
    mlp = 2 * 3 * H * (TOPK * FFN_E + SHARED)      # identical for the dense control
    router = 2 * H * n_exp(a) if a.mode.startswith("moe") else 0
    return dict(attn_lin=attn_lin, attn_core=attn_core, mlp=mlp, router=router,
                total=attn_lin + attn_core + mlp + router)


def timed(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


class ModuleTimer:
    """CUDA-event time per module class (forward), summed over layers."""
    def __init__(self, block):
        self.ev, self.handles = defaultdict(list), []
        for layer in block.layers:
            mods = {"attention": layer.self_attention, "mlp": layer.mlp}
            for sub in ("router", "experts", "shared_experts"):
                m = getattr(layer.mlp, sub, None)
                if isinstance(m, torch.nn.Module):
                    mods[sub] = m
            for name, m in mods.items():
                self.handles.append(m.register_forward_pre_hook(self._pre(name)))
                self.handles.append(m.register_forward_hook(self._post(name)))
        self.open = {}

    def _pre(self, name):
        def f(mod, args):
            e = torch.cuda.Event(enable_timing=True); e.record(); self.open[id(mod)] = e
        return f

    def _post(self, name):
        def f(mod, args, out):
            e = torch.cuda.Event(enable_timing=True); e.record(); self.ev[name].append((self.open.pop(id(mod)), e))
        return f

    def result(self, n_iters):
        torch.cuda.synchronize()
        out = {k: sum(s.elapsed_time(e) for s, e in v) / n_iters for k, v in self.ev.items()}
        for h in self.handles:
            h.remove()
        return out                                  # ms per iteration, all layers


CATS = [("comm", r"nccl"), ("attention core", r"flash|fmha|cudnn|sdpa|fused_attn|attn_fwd|attn_bwd"),
        ("gemm", r"gemm|xmma|nvjet|cutlass|cublas|sm90_|sm100_"),
        ("permute / sort / index", r"permut|sort|scatter|gather|index|histogram|cumsum|unique|moe_|nonzero"),
        ("router (topk / softmax)", r"topk|softmax|top_k"), ("norm", r"norm|rms"),
        ("copy / memset", r"memcpy|memset|copy|Memcpy|Memset|cat_|CatArray"),
        ("elementwise / activation", r"elementwise|vectorized|swiglu|silu|act|reduce|unrolled|mul_|add_")]


def kernel_classes(fn, iters):
    """Profile `iters` calls: GPU time per kernel class (ms per iteration) and GPU-busy fraction of wall time."""
    from torch.profiler import ProfilerActivity, profile
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / iters * 1e3
    cats, top = defaultdict(float), defaultdict(float)
    for ev in prof.key_averages():
        t = getattr(ev, "self_device_time_total", None)
        if t is None:
            t = getattr(ev, "self_cuda_time_total", 0.0)
        if not t:
            continue
        ms = t / 1e3 / iters
        cat = next((c for c, rx in CATS if re.search(rx, ev.key, re.I)), "other")
        cats[cat] += ms
        top[ev.key[:90]] += ms
    busy = sum(cats.values())
    fp8_ms = sum(v for k, v in top.items() if re.search(r"e4m3|e5m2|fp8|f8f8|float8|_f8_|qqtst|blk128|vec128|block_scaled|blockwise|qdq|quant|amax|cast_transpose", k, re.I))
    return dict(wall_ms=wall, gpu_busy_ms=busy, gpu_busy_frac=busy / wall if wall else None, fp8_kernel_ms=fp8_ms,
                classes=dict(sorted(cats.items(), key=lambda kv: -kv[1])),
                top_kernels=dict(sorted(top.items(), key=lambda kv: -kv[1])[:15]))


SYNC_API = ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaEventSynchronize", "cudaMemcpy",
            "cudaMemcpyAsync", "cuMemcpyDtoH", "cudaStreamWaitEvent")
LAUNCH_API = ("cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC", "cudaGraphLaunch",
              "cudaLaunchCooperativeKernel")
HOST_SYNC_OPS = ("aten::_local_scalar_dense", "aten::item", "aten::nonzero", "aten::tolist")


def host_profile(fn, iters, layers):
    """CPU side of `iters` calls: how often and how long the host blocks on the GPU (syncs, blocking copies) and how
    many kernels it launches. GPU idle with the host rarely blocked = launch/Python-bound; GPU idle with the host
    blocked often = sync-bound (each sync drains the GPU queue, which then waits for the host to refill it)."""
    from torch.profiler import ProfilerActivity, profile
    fn(); torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) / iters * 1e3
    sync_ms = launch_ms = 0.0
    n_sync = n_launch = n_host_sync_ops = 0
    for ev in prof.key_averages():
        cpu = getattr(ev, "self_cpu_time_total", 0.0) / 1e3 / iters
        if ev.key in SYNC_API:
            sync_ms += cpu; n_sync += ev.count / iters
        elif ev.key in LAUNCH_API:
            launch_ms += cpu; n_launch += ev.count / iters
        elif ev.key in HOST_SYNC_OPS:
            n_host_sync_ops += ev.count / iters
    return dict(wall_ms_profiled=wall, host_blocked_ms=sync_ms, host_blocked_frac=sync_ms / wall if wall else None,
                launch_api_ms=launch_ms, n_sync_calls=n_sync, n_launches=n_launch,
                n_host_sync_ops=n_host_sync_ops, syncs_per_layer=n_sync / layers, launches_per_layer=n_launch / layers)


def memory_profile(train, block, T, layers):
    """Peak memory of one fwd+bwd above the resident weights, net of the weight gradients: activation bytes per
    token per layer, to scale to the real trainer (layers per pipeline stage x micro-batches in flight)."""
    torch.cuda.synchronize(); torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    train(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    grad_bytes = sum(p.numel() * p.element_size() for p in block.parameters() if p.requires_grad)
    act = peak - base - grad_bytes
    return dict(weights_gb=base / 1e9, peak_gb=peak / 1e9, grad_gb=grad_bytes / 1e9,
                act_bytes_per_token_layer=act / (T * layers))


def rng_generators():
    """Graph-safe generators held by Megatron's / Transformer Engine's RNG trackers. A graph must register every
    generator its ops draw from (only the default CUDA generator is registered automatically)."""
    gens = []
    try:
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        gens += list((getattr(get_cuda_rng_tracker(), "states_", None) or {}).values())
    except Exception:  # noqa: BLE001
        pass
    try:
        from transformer_engine.pytorch.distributed import get_all_rng_states
        gens += list(get_all_rng_states().values())
    except Exception:  # noqa: BLE001
        pass
    out, seen = [], set()
    for gen in gens:
        if isinstance(gen, torch.Generator) and id(gen) not in seen:
            seen.add(id(gen)); out.append(gen)
    return out


def graph_bench(a, block, emb, x, g, iters, warmup):
    """The same block replayed as a CUDA graph: no Python and no per-kernel launches per step. --graph fwd captures
    the no-grad forward (the log-prob pass); --graph train captures forward + backward with
    torch.cuda.make_graphed_callables (the training pass). Needs static shapes and no host syncs: use --capacity."""
    params = [p for p in block.parameters() if p.requires_grad]
    if a.graph == "fwd":
        sx = x.clone()
        side = torch.cuda.Stream(); side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.no_grad():
            for _ in range(3):
                block(hidden_states=sx, attention_mask=None, rotary_pos_emb=emb)
        torch.cuda.current_stream().wait_stream(side)
        cg = torch.cuda.CUDAGraph()
        gens = rng_generators()
        for gen in gens:
            cg.register_generator_state(gen)
        print(f"  graph: registered {len(gens)} tracker generator(s)", flush=True)
        with torch.no_grad(), torch.cuda.graph(cg):
            sout = block(hidden_states=sx, attention_mask=None, rotary_pos_emb=emb)
        sout = sout[0] if isinstance(sout, tuple) else sout
        # Correctness: the replay must compute what eager computes (same input, same weights)
        with torch.no_grad():
            ref = block(hidden_states=x, attention_mask=None, rotary_pos_emb=emb)
        ref = ref[0] if isinstance(ref, tuple) else ref
        cg.replay(); torch.cuda.synchronize()
        check = dict(out_rel_err=((sout.float() - ref.float()).norm() / ref.float().norm()).item())
        return timed(cg.replay, iters, warmup), check

    class Wrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.block = block

        def forward(self, h):
            out = self.block(hidden_states=h, attention_mask=None, rotary_pos_emb=emb)
            return out[0] if isinstance(out, tuple) else out

    # The eager passes earlier in this process left the parameters' AccumulateGrad nodes tied to the default stream;
    # capture runs on a side stream, so redirect those stale references to it
    if hasattr(torch.autograd.graph, "set_override_stale_capture_stream"):
        torch.autograd.graph.set_override_stale_capture_stream(True)
    xg = x.clone().requires_grad_(True)
    try:    # Transformer Engine's version registers the RNG trackers' generators with each graph
        from transformer_engine.pytorch import make_graphed_callables
        print("  graph: transformer_engine.pytorch.make_graphed_callables", flush=True)
    except ImportError:
        make_graphed_callables = torch.cuda.make_graphed_callables
        print("  graph: torch.cuda.make_graphed_callables", flush=True)
    # Eager reference gradients for the correctness check: first weights, an expert weight, and the input
    named = [(n, p) for n, p in block.named_parameters() if p.requires_grad]
    pick = [named[0], next((x for x in named if "experts" in x[0]), named[-1]), named[-1]]
    xr = x.clone().requires_grad_(True)
    out = block(hidden_states=xr, attention_mask=None, rotary_pos_emb=emb)
    (out[0] if isinstance(out, tuple) else out).backward(g)
    ref = {n: p.grad.detach().float().clone() for n, p in pick}
    ref_x = xr.grad.detach().float().clone()
    for p in params:
        p.grad = None
    graphed = make_graphed_callables(Wrap(), (xg,), num_warmup_iters=3)

    def step():
        out = graphed(xg)
        out.backward(g)
        for p in params:
            p.grad = None
        xg.grad = None
    t = timed(step, iters, warmup)
    for p in params:
        p.grad = None
    xg.grad = None
    xg.data.copy_(x)
    graphed(xg).backward(g); torch.cuda.synchronize()
    rel = lambda a_, b_: ((a_ - b_).norm() / b_.norm().clamp_min(1e-30)).item()  # noqa: E731
    check = {f"grad_rel_err[{n}]": rel(p.grad.float(), ref[n]) for n, p in pick if p.grad is not None}
    check["input_grad_rel_err"] = rel(xg.grad.float(), ref_x) if xg.grad is not None else None
    return t, check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHS), default="q30")
    ap.add_argument("--mode", choices=["moe", "moe16", "dense"], default="moe")
    ap.add_argument("--local-experts", type=int, default=16)     # moe16: experts held by one EP rank
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dispatcher", default="alltoall")      # one GPU: dispatch is a local permute
    ap.add_argument("--lb", default="aux_loss")              # router load balancing (aux_loss | none)
    ap.add_argument("--permute-fusion", type=int, default=1)
    ap.add_argument("--capacity", type=float, default=0.0)  # >0: expert capacity factor + padding (sync-free)
    ap.add_argument("--graph", choices=["none", "fwd", "train"], default="none")
    ap.add_argument("--fp8", choices=["none", "blockwise", "tensorwise", "delayed"], default="none")  # FP8 training recipe   # also time the pass as a CUDA graph
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    set_arch(a.arch)
    if a.mode.startswith("moe") and E == 0:
        ap.error(f"--arch {a.arch} is dense: use --mode dense")
    init(graph=a.graph != "none")
    torch.manual_seed(0)
    block, emb, cfg = build(a)
    if a.mode.startswith("moe") and a.lb != "none":
        try:                                         # the aux-loss backward needs a scale on the right device
            from megatron.core.transformer.moe.moe_utils import MoEAuxLossAutoScaler
            MoEAuxLossAutoScaler.set_loss_scale(torch.ones(1, device="cuda"))
        except Exception as e:  # noqa: BLE001
            print(f"  note: could not set aux-loss scale ({e})")
    T = a.seq * a.batch
    x = torch.randn(a.seq, a.batch, H, device="cuda", dtype=torch.bfloat16) * 0.5
    xg = x.clone().requires_grad_(True)
    g = torch.randn_like(x)
    params = [p for p in block.parameters() if p.requires_grad]

    def fwd():
        with torch.no_grad():
            block(hidden_states=x, attention_mask=None, rotary_pos_emb=emb)

    def train():
        out = block(hidden_states=xg, attention_mask=None, rotary_pos_emb=emb)
        out = out[0] if isinstance(out, tuple) else out
        out.backward(g)
        for p in params:
            p.grad = None
        xg.grad = None

    print(f"== {a.arch} {a.mode}: {a.layers} layers, {a.batch} x {a.seq} = {T} tokens per micro-batch"
          + (f", {T * TOPK // n_exp(a)} tokens per expert" if a.mode.startswith("moe") else "")
          + (f", capacity factor {a.capacity} (padded, sync-free)" if a.capacity > 0 else "")
          + (f", FP8 {a.fp8}" if a.fp8 != "none" else ""), flush=True)
    t_f = timed(fwd, a.iters, a.warmup)
    t_t = timed(train, a.iters, a.warmup)
    fl = flops_per_token_layer(a)
    f_fwd = fl["total"] * T * a.layers
    mfu_f, mfu_t = f_fwd / t_f / PEAK, 3 * f_fwd / t_t / PEAK
    print(f"  forward  {t_f * 1e3:8.1f} ms  MFU {mfu_f:.3f}", flush=True)
    print(f"  fwd+bwd  {t_t * 1e3:8.1f} ms  MFU {mfu_t:.3f}", flush=True)

    mt = ModuleTimer(block)
    n = 5
    for _ in range(n):
        fwd()
    mods = mt.result(n)
    if "experts" in mods:
        mods["mlp: dispatch/combine/other"] = mods["mlp"] - mods["experts"] - mods.get("router", 0.0)
    mlp_ms = mods.get("experts", mods.get("mlp"))
    mlp_eff = fl["mlp"] * T * a.layers / (mlp_ms / 1e3) / PEAK if mlp_ms else None
    attn_eff = (fl["attn_lin"] + fl["attn_core"]) * T * a.layers / (mods["attention"] / 1e3) / PEAK
    print("  forward by module (ms, all layers): " + ", ".join(f"{k} {v:.1f}" for k, v in mods.items()), flush=True)
    print(f"  forward efficiency: attention {attn_eff:.3f}, "
          f"{'expert GEMMs' if a.mode.startswith('moe') else 'dense MLP'} {mlp_eff:.3f}", flush=True)

    kc_f = kernel_classes(fwd, 5)
    kc_t = kernel_classes(train, 5)
    for lab, kc in (("forward", kc_f), ("fwd+bwd", kc_t)):
        print(f"  {lab} kernels: GPU busy {kc['gpu_busy_frac']:.0%} of wall; "
              + ", ".join(f"{k} {v:.1f}" for k, v in kc["classes"].items()), flush=True)
    hp_f = host_profile(fwd, 5, a.layers)
    hp_t = host_profile(train, 5, a.layers)
    for lab, hp in (("forward", hp_f), ("fwd+bwd", hp_t)):
        print(f"  {lab} host: blocked on GPU {hp['host_blocked_ms']:.1f} of {hp['wall_ms_profiled']:.1f} ms "
              f"({hp['n_sync_calls']:.0f} sync calls, {hp['syncs_per_layer']:.1f}/layer; {hp['n_host_sync_ops']:.0f} "
              f".item/nonzero-type ops); {hp['n_launches']:.0f} launches ({hp['launches_per_layer']:.0f}/layer, "
              f"{hp['launch_api_ms']:.1f} ms in launch calls)", flush=True)
    mem = memory_profile(train, block, T, a.layers)
    if a.fp8 != "none":   # FP8 kernel names vary by library: judge by the MLP efficiency (> 1 of bf16 peak = FP8 GEMMs)
        print(f"  FP8 check: dense MLP at {mlp_eff:.2f} of bf16 peak (above 1 only with FP8 GEMMs); "
              f"FP8/quantisation-named kernels {kc_t['fp8_kernel_ms']:.1f} ms of fwd+bwd", flush=True)
    print(f"  memory: weights {mem['weights_gb']:.2f} GB, fwd+bwd peak {mem['peak_gb']:.2f} GB, activations "
          f"{mem['act_bytes_per_token_layer'] / 1e3:.1f} kB per token per layer", flush=True)
    res = dict(args=vars(a), tokens=T, tokens_per_expert=T * TOPK // n_exp(a) if a.mode.startswith("moe") else None,
               flops_per_token_layer=fl, fwd_ms=t_f * 1e3, train_ms=t_t * 1e3, mfu_fwd=mfu_f, mfu_train=mfu_t,
               fwd_modules_ms=mods, mlp_eff_fwd=mlp_eff, attn_eff_fwd=attn_eff, kernels_fwd=kc_f, kernels_train=kc_t,
               host_fwd=hp_f, host_train=hp_t, memory=mem,
               versions=dict(torch=torch.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name()))
    try:
        import megatron.core as mc
        import transformer_engine as te
        res["versions"].update(mcore=getattr(mc, "__version__", "?"), te=te.__version__)
    except Exception:  # noqa: BLE001
        pass
    with open(a.out, "w") as fh:                     # eager results first: they survive a failed capture
        json.dump(res, fh, indent=1)
    if a.graph != "none":
        eager = t_f if a.graph == "fwd" else t_t
        flops = f_fwd if a.graph == "fwd" else 3 * f_fwd
        try:
            t_g, check = graph_bench(a, block, emb, x, g, a.iters, a.warmup)
            res["graph"] = dict(pass_=a.graph, eager_ms=eager * 1e3, graph_ms=t_g * 1e3, speedup=eager / t_g,
                                mfu_eager=flops / eager / PEAK, mfu_graph=flops / t_g / PEAK, check=check)
            print(f"  CUDA graph ({a.graph}): {eager * 1e3:.1f} -> {t_g * 1e3:.1f} ms ({eager / t_g:.2f}x), "
                  f"MFU {flops / eager / PEAK:.3f} -> {flops / t_g / PEAK:.3f}", flush=True)
            print("  graph vs eager (relative error; bf16 noise is ~1e-3, a skipped computation ~1): "
                  + ", ".join(f"{k} {v:.1e}" for k, v in check.items() if v is not None), flush=True)
        except Exception as e:  # noqa: BLE001
            import traceback
            res["graph"] = dict(pass_=a.graph, error=f"{type(e).__name__}: {e}"[:800],
                                trace=traceback.format_exc()[-3000:])
            print(f"  CUDA graph ({a.graph}) FAILED: {type(e).__name__}: {str(e)[:300]}", flush=True)
            print("  traceback (last frames):\n" + "\n".join("    " + ln for ln in
                  traceback.format_exc().strip().splitlines()[-24:]), flush=True)
        with open(a.out, "w") as fh:
            json.dump(res, fh, indent=1)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
