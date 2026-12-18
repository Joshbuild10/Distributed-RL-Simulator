"""Small-batch decode latency with vLLM: the per-token time the paper's ceiling scales with (one sequence per
engine). Runs with the vLLM venv's python (latency_sweep.sh finds it). Two modes:

  fixed  b random-token prompts, forced output length (ignore_eos), greedy. Time per output token =
         (t(L2) - t(L1)) / (L2 - L1), so prefill and fixed per-request costs cancel. Compared with the model
         by `analyse.py latency`.
  real   math prompts (math_prompts.json), Qwen3 chat template (thinking on), RL sampling (temperature 1),
         natural lengths. For speculative decoding, whose speed depends on the text: random tokens would give
         near-zero acceptance. Reports output tokens per second per sequence and the draft acceptance rate.

    python latency.py --model Qwen/Qwen3-8B --tp 1 [--quant fp8] --mode fixed --batches 1,2,4,8 --out f.json
    python latency.py --model Qwen/Qwen3-8B --tp 1 --mode real --spec eagle3:RedHatAI/Qwen3-8B-speculator.eagle3
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import time
from pathlib import Path

from vllm import LLM, SamplingParams

HERE = Path(__file__).resolve().parent


def spec_config(spec: str | None, k: int):
    if not spec or spec == "none":
        return None
    if spec == "ngram":
        return {"method": "ngram", "num_speculative_tokens": k, "prompt_lookup_max": 4, "prompt_lookup_min": 2}
    method, draft = spec.split(":", 1)                       # e.g. eagle3:RedHatAI/Qwen3-8B-speculator.eagle3
    return {"method": method, "model": draft, "num_speculative_tokens": k}


def spec_counters(llm) -> dict:
    """Draft/accepted token counters from vLLM's metrics (V1 engine); empty if unavailable."""
    out = {}
    try:
        for m in llm.get_metrics():
            if m.name in ("vllm:spec_decode_num_draft_tokens", "vllm:spec_decode_num_accepted_tokens"):
                out[m.name.split(":")[1]] = getattr(m, "value", None)
    except Exception:  # noqa: BLE001
        pass
    return out


def timed(llm, prompts, sp) -> tuple[float, list]:
    t0 = time.perf_counter()
    res = llm.generate(prompts, sp, use_tqdm=False)
    return time.perf_counter() - t0, res


def run_fixed(llm, a, rec):
    rng = random.Random(0)
    vocab = llm.get_tokenizer().vocab_size
    L1, L2 = a.lens
    for b in a.batches:
        prompts = [{"prompt_token_ids": [rng.randrange(1000, vocab - 1000) for _ in range(a.input_len)]} for _ in range(b)]
        t = {}
        for L in (L1, L2):
            sp = SamplingParams(temperature=0.0, max_tokens=L, ignore_eos=True)
            for _ in range(a.warmup):
                timed(llm, prompts, sp)
            t[L] = [timed(llm, prompts, sp)[0] for _ in range(a.iters)]
        tpot = (st.median(t[L2]) - st.median(t[L1])) / (L2 - L1)
        rec["fixed"].append(dict(batch=b, input_len=a.input_len, lens=[L1, L2], t=t, tpot_s=tpot,
                                 tok_s_per_seq=1 / tpot, tok_s_total=b / tpot))
        print(f"  b={b}: {tpot * 1e3:.2f} ms/token  ({1 / tpot:.0f} tok/s per sequence, {b / tpot:.0f} total)", flush=True)


def run_real(llm, a, rec):
    tok = llm.get_tokenizer()
    probs = json.loads((HERE / "math_prompts.json").read_text())
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in probs]
    sp = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=a.real_max_tokens, seed=0)
    llm.generate(texts[:1], SamplingParams(max_tokens=32), use_tqdm=False)          # warm-up
    for b in a.batches:
        c0 = spec_counters(llm)
        rows = []
        for i in range(0, min(len(texts), a.real_prompts * b), b):                  # a.real_prompts batches of b
            dt, res = timed(llm, texts[i:i + b], sp)
            n = [len(r.outputs[0].token_ids) for r in res]
            rows.append(dict(t=dt, tokens=n))
        c1 = spec_counters(llm)
        tok_s_seq = st.median(max(r["tokens"]) / r["t"] for r in rows)              # longest sequence sets the time
        acc = None
        if c1.get("num_draft_tokens") and c0.get("num_draft_tokens") is not None:
            d = c1["num_draft_tokens"] - c0["num_draft_tokens"]
            acc = (c1["num_accepted_tokens"] - c0["num_accepted_tokens"]) / d if d else None
        rec["real"].append(dict(batch=b, batches=rows, tok_s_per_seq=tok_s_seq, acceptance=acc))
        print(f"  real b={b}: {tok_s_seq:.0f} tok/s per sequence over {len(rows)} batches"
              + (f", acceptance {acc:.2f}" if acc is not None else ""), flush=True)


def run_natural(llm, a, rec):
    """Rollout-like batch: every prompt x G samples submitted at once, natural lengths up to the cap. vLLM's
    paged KV and continuous batching then set the concurrency; analyse.py compares the throughput with the
    model's peak and expected KV sizing at the measured length distribution."""
    tok = llm.get_tokenizer()
    probs = json.loads((HERE / "math_prompts.json").read_text())
    # Render to text, then encode: apply_chat_template(tokenize=True) returns a BatchEncoding in recent transformers
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in probs]
    ids = [list(tok.encode(t, add_special_tokens=False)) for t in texts]
    plen = max(len(x) for x in ids)
    sp = SamplingParams(n=a.gens, temperature=1.0, top_p=1.0, max_tokens=a.cap - plen, seed=0)
    llm.generate([{"prompt_token_ids": ids[0]}], SamplingParams(max_tokens=32), use_tqdm=False)   # warm-up
    dt, res = timed(llm, [{"prompt_token_ids": x} for x in ids], sp)
    lens = [len(o.token_ids) for r in res for o in r.outputs]
    rec["natural"] = dict(prompts=len(ids), gens=a.gens, cap=a.cap, max_tokens=a.cap - plen,
                          prompt_lens=[len(x) for x in ids], gen_lens=lens, elapsed_s=dt,
                          out_tok_s=sum(lens) / dt, censored=sum(n >= a.cap - plen for n in lens) / len(lens))
    m = st.mean(lens)
    print(f"  natural cap {a.cap}: {len(lens)} samples, E[R] {m:.0f}, cv {st.pstdev(lens) / m:.2f}, max {max(lens)}, "
          f"censored {100 * rec['natural']['censored']:.1f}%; {sum(lens) / dt:.0f} output tok/s in {dt:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--quant", default=None)                 # fp8 = vLLM online FP8 (weights + activations)
    ap.add_argument("--kv-dtype", default="auto")            # fp8 = FP8 KV cache (vLLM, unit scales)
    ap.add_argument("--spec", default=None)                  # none | ngram | eagle3:<draft repo>
    ap.add_argument("--spec-k", type=int, default=3)
    ap.add_argument("--mode", choices=["fixed", "real", "natural"], default="fixed")
    ap.add_argument("--gens", type=int, default=32)          # natural mode: samples per prompt
    ap.add_argument("--cap", type=int, default=16384)        # natural mode: max total sequence length
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--input-len", type=int, default=512)
    ap.add_argument("--lens", default="128,1024")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--real-prompts", type=int, default=4)   # batches of b per batch size in real mode
    ap.add_argument("--real-max-tokens", type=int, default=2048)
    ap.add_argument("--mem", type=float, default=0.9)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.batches = [int(x) for x in a.batches.split(",")]
    a.lens = [int(x) for x in a.lens.split(",")]
    max_len = a.cap if a.mode == "natural" else max(a.input_len + a.lens[1], 1024 + a.real_max_tokens) + 64
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, quantization=a.quant, kv_cache_dtype=a.kv_dtype, gpu_memory_utilization=a.mem,
              max_model_len=max_len, seed=0, speculative_config=spec_config(a.spec, a.spec_k))
    import vllm
    rec = dict(model=a.model, tp=a.tp, quant=a.quant, kv_dtype=a.kv_dtype, spec=a.spec, spec_k=a.spec_k, mode=a.mode, mem=a.mem,
               vllm=vllm.__version__, fixed=[], real=[])
    print(f"== {a.model} tp{a.tp} quant={a.quant} kv={a.kv_dtype} spec={a.spec} mode={a.mode}", flush=True)
    {"fixed": run_fixed, "real": run_real, "natural": run_natural}[a.mode](llm, a, rec)
    Path(a.out).write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
