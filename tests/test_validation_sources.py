"""Offline integrity checks for the extended validation data (validation/sources, validation/extended/moe_decode.py).

The network check against the upstream files is `python -m validation.extended.nemo_rl --check-sources`."""
from specs import AlgoSpec
from feasibility.models import MODELS
from validation.extended import moe_decode, nemo_rl as N


def test_moe_read_reduces_to_model_py_at_one_sequence():
    a = AlgoSpec()
    for m in MODELS.values():
        base = min(a.b_weights_inf * (m.p_active + m.p_head), a.b_weights_inf * m.p_total)
        assert abs(moe_decode.decode_read_bytes(m, a, 1) - base) <= 1e-9 * base
        assert moe_decode.decode_read_bytes(m, a, 4096) <= a.b_weights_inf * m.p_total * (1 + 1e-12)
        if not m.is_moe:
            assert moe_decode.decode_read_bytes(m, a, 4096) == base


def test_patch_is_scoped():
    import model
    before = model.rollout_terms
    with moe_decode.patched():
        assert model.rollout_terms is moe_decode.ROLLOUT_TERMS_FIXED
    assert model.rollout_terms is before


def test_perf_rows_agree_with_their_recipes():
    """Every annotated table row: GPUs, P x G, T-GBS, max length, vLLM TP/PP and policy match the recipe."""
    n = 0
    for r in N.PERF:
        rec = N.RECIPES.get((r["release"], r["recipe"]))
        if rec is None:
            continue
        n += 1
        tp, pp = (int(x) for x in r["gen_tp_pp"].strip("[]").split(","))
        assert r["gpus"] == rec["cluster_nodes"] * rec["gpus_per_node"], r
        assert r["g_gbs"] == rec["prompts_per_step"] * rec["gens_per_prompt"], r
        assert r["t_gbs"] == rec["train_gbs"], r
        assert r["t_max_seq"] == rec["max_total_seq"], r
        assert (tp, pp) == (rec["vllm_tp"], rec["vllm_pp"]), r
        policy = "On policy" if not rec["async_grpo"] else f"{int(rec['max_age'])}-step Off"
        assert r["policy"] == policy, r
    assert n == 40


def test_release_contents():
    by = {}
    for r in N.PERF:
        by[r["release"]] = by.get(r["release"], 0) + 1
    assert by == {"v0.8.0": 35, "v0.6.0": 18, "v0.5.0": 23}
    assert len(N.rows("v0.8.0")) == 29            # 35 minus 6 Nemotron-3-Super (hybrid Mamba) rows
    assert 80 <= N.PROMPT_LEN <= 150               # implied by on-policy tok/s; OpenMathInstruct-2 prompts are short
