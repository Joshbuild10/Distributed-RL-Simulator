"""Offline integrity checks for the extended validation data (validation/extended/sources) and the MoE decode read.

The network check against the upstream files is `python -m validation.extended.nemo_rl --check-sources`."""
from feasibility.models import MODELS
from validation.extended import nemo_rl as N
from validation.presets import GLM45_AIR


def test_moe_read_reduces_to_active_at_one_sequence():
    """decode_read_params: p_active + head at s = 1, monotone in s, capped at p_total; dense ignores s."""
    for m in list(MODELS.values()) + [GLM45_AIR]:
        one = min(m.p_active + m.p_head, m.p_total)
        assert abs(m.decode_read_params(1) - one) <= 1e-9 * one
        reads = [m.decode_read_params(s) for s in (1, 8, 64, 4096)]
        assert reads == sorted(reads) and reads[-1] <= m.p_total
        if m.is_moe:
            assert m.p_routed and reads[-1] > 2 * reads[0], m.name
        else:
            assert reads[-1] == one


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
