"""Opt-in MoE decode correction (paper/REVIEW.md item M39). Does NOT modify model.py.

model.rollout_terms charges every decode step b * (p_active + p_head) bytes of weight reads. That is exact for
a dense model and for an MoE model serving ONE sequence, but a serving group decoding s sequences at once
reads every routed expert that any of the s tokens selects. With uniform top-k routing over E experts the
expected fraction of routed-expert weights touched per step is

    f(s) = 1 - (1 - k/E)^s

so the per-step read is

    M_read(s) = b * [ (N_act - N_exp * k/E)  +  N_head  +  N_exp * f(s) ]      (clamped like model.py, at b * N_tot)

f(1) = k/E recovers the current M_act term exactly; f(s) -> 1 as s grows, so the read tends to all weights.
Uniform routing maximises the number of distinct experts touched, so this is an UPPER bound on the read
(real, skewed routing touches fewer) and the corrected decode time is a pessimistic bound for MoE.

Use:
    from validation.extended.moe_decode import patched
    with patched():                       # model.rollout_terms uses M_read(seqs_per_wave) inside the block
        r = model.simulate(scenario)

The patch rebuilds rollout_terms from its own source with one line swapped, so it tracks any other edits to
model.py; the anchor assert fails loudly if that line ever changes.
"""
from __future__ import annotations

import inspect
from contextlib import contextmanager

import model

# Routed-expert weights (all MoE layers), experts per layer E, experts per token k.
# Keys are ModelSpec.name strings. 'verified' = checked against the HF config.json on 2026-12-09.
ROUTING = {
    # 48 layers, all MoE (decoder_sparse_step 1); expert FFN 3*d*moe_ffn
    "Qwen3-30B-A3B (MoE)":        dict(n_exp=48 * 128 * 3 * 2048 * 768,  E=128, k=8, verified=True),
    # 94 layers, all MoE
    "Qwen3-235B-A22B (MoE)":      dict(n_exp=94 * 128 * 3 * 4096 * 1536, E=128, k=8, verified=True),
    # 61 layers, first_k_dense_replace 3 -> 58 MoE layers; 1 shared expert counted as non-expert (always read)
    "DeepSeek-V3/R1 (MoE, MLA)":  dict(n_exp=58 * 256 * 3 * 7168 * 2048, E=256, k=8, verified=True),
    # 46 layers, first_k_dense_replace 1 -> 45 MoE layers; 1 shared expert (INTELLECT-3 base model)
    "GLM-4.5-Air (MoE 106B/12B)": dict(n_exp=45 * 128 * 3 * 4096 * 1408, E=128, k=8, verified=True),
    # HF config is gated: 24 MoE layers (every other of 48), 128 experts, top-1 + shared, expert FFN 8192
    "Llama4-402B-A17B":           dict(n_exp=24 * 128 * 3 * 5120 * 8192, E=128, k=1, verified=False),
    # Architecture is itself an estimate (Kimi-K2 pattern: 384 experts, top-8, ~96% of params routed)
    "Kimi-K3 (MoE, MLA, EST arch)": dict(n_exp=0.96 * 2.4e12, E=384, k=8, verified=False),
}


def touched_fraction(k: int, E: int, s: float) -> float:
    """Expected fraction of one layer's routed experts selected by s tokens under uniform top-k routing."""
    return 1.0 - (1.0 - k / E) ** max(1.0, s)


def decode_read_bytes(m, a, s: float) -> float:
    """Weight bytes one serving group reads per decode step with s sequences in flight.

    Dense models, unlisted MoE models, and s in {0, inf} return exactly model.py's mem_weights_decode."""
    base = min(a.b_weights_inf * (m.p_active + m.p_head), a.b_weights_inf * m.p_total)
    r = ROUTING.get(m.name)
    if not m.is_moe or r is None or not s or s == float("inf"):
        return base
    non_expert_active = m.p_active - r["n_exp"] * r["k"] / r["E"]
    read = non_expert_active + m.p_head + r["n_exp"] * touched_fraction(r["k"], r["E"], s)
    return min(a.b_weights_inf * read, a.b_weights_inf * m.p_total)


def read_multiplier(m, a, s: float) -> float:
    """M_read(s) / M_read(1): how much more weight traffic a decode step costs at s sequences in flight."""
    return decode_read_bytes(m, a, s) / decode_read_bytes(m, a, 1)


_OLD = 't_dec_mem = (mem_weights_decode * rl.response_len_mean) / grp_bw if bw_eff else float("inf")'
_NEW = 't_dec_mem = (_decode_read_bytes(m, a, seqs_per_wave) * rl.response_len_mean) / grp_bw if bw_eff else float("inf")'
_src = inspect.getsource(model.rollout_terms)
assert _src.count(_OLD) == 1, "model.rollout_terms changed: update the patch anchor in validation/extended/moe_decode.py"
_ns = dict(vars(model))
_ns["_decode_read_bytes"] = decode_read_bytes
exec(compile(_src.replace(_OLD, _NEW), "<moe_decode patched rollout_terms>", "exec"), _ns)
ROLLOUT_TERMS_FIXED = _ns["rollout_terms"]
ROLLOUT_TERMS_ORIGINAL = model.rollout_terms


@contextmanager
def patched(on: bool = True):
    """Swap model.rollout_terms for the expert-touch version inside the block (no-op if on=False)."""
    orig = model.rollout_terms
    if on:
        model.rollout_terms = ROLLOUT_TERMS_FIXED
    try:
        yield
    finally:
        model.rollout_terms = orig


def _self_check():
    """s = 1 must reproduce model.py's read exactly; dense models must be untouched at any s."""
    from specs import AlgoSpec
    from feasibility.models import MODELS
    a = AlgoSpec()
    for m in MODELS.values():
        base = min(a.b_weights_inf * (m.p_active + m.p_head), a.b_weights_inf * m.p_total)
        assert abs(decode_read_bytes(m, a, 1) - base) <= 1e-9 * base, m.name
        if not m.is_moe:
            assert decode_read_bytes(m, a, 512) == base, m.name


_self_check()


if __name__ == "__main__":
    from specs import AlgoSpec
    from feasibility.models import MODELS
    from validation.presets import GLM45_AIR
    a = AlgoSpec()
    print("Decode weight-read multiplier M_read(s)/M_read(1) under uniform top-k routing")
    for m in [MODELS[k] for k in ("Qwen3-30B-A3B", "Qwen3-235B-A22B", "DeepSeek-V3", "Llama4-402B-A17B", "Kimi-K3")] + [GLM45_AIR]:
        r = ROUTING[m.name]
        print(f"  {m.name:30s} {'' if r['verified'] else '(unverified) '}" +
              "  ".join(f"s={s}: {read_multiplier(m, a, s):4.1f}x" for s in (1, 8, 64, 512)))
