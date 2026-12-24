"""LaTeX tables from results/cases.csv and results/montecarlo_{dense,moe}.csv, for the paper's sensitivity appendix.
    python -X utf8 experiments/sensitivity/tables.py      # -> results/tables.tex; prints the Monte Carlo summary
The charts are 4a and 4b of the main results: python -m analysis build sensitivity_ranges sensitivity_stock
(add --set model=Llama4-402B-A17B --out DIR for the MoE version)."""
import csv, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
R = Path(__file__).resolve().parent / "results"
CASES = {r["case"]: r for r in csv.DictReader(open(R / "cases.csv"))}
SETS = [("A", "Efficiencies"), ("B", "+ evader's methods"), ("C", "+ workload")]
MODELS = {"dense": dict(pre="", unit=26, cols=[("1e25", r"$10^{25}$ FLOP"), ("2.5e26", "Grok-4")]),
          "moe": dict(pre="moe/", unit=25, cols=[("1e25", r"$10^{25}$ FLOP")])}

def gpus(x):
    if x in ("infeasible", "", np.inf): return "–"
    x = float(x); return f"{x:,.0f}" if x < 9950 else f"{x/1e3:.0f}k"
def num(v): return f"{v:.0f}" if v >= 9.95 else f"{v:.1f}" if v >= .995 else f"{v:.2f}"
def mc(model): return list(csv.DictReader(open(R / f"montecarlo_{model}.csv")))
def pct(rows, s, col, p=(5, 25, 50, 75, 95)):
    v = np.array([float(r[col]) if r[col] not in ("", "infeasible") else np.inf for r in rows if r["set"] == s])
    return np.percentile(v, p), v
def share(rows, s, budget): v = pct(rows, s, "ceiling")[1]; return np.mean(v >= budget)

TAB = [("Trainer / inference MFU", r"40/30\% $\rightarrow$ 20/15\%", "mfu/pess"), ("Usable HBM", r"100\% $\rightarrow$ 85\%", "hbm/pess"),
       ("Decoding speed", r"1 $\rightarrow$ 0.75$\times$", "decode/0.75x"), ("", r"1 $\rightarrow$ 0.5$\times$", "decode/pess 0.5x"),
       ("Link utilisation", r"100\% $\rightarrow$ 70\%", "link/pess 70%"), ("Maximum staleness $k$", r"2 $\rightarrow$ 1", "staleness/pess k=1"),
       ("Gradient compression", r"150$\times$ $\rightarrow$ 50$\times$", "grad comp/pess 50x"), ("Weight compression", r"16$\times$ $\rightarrow$ 4$\times$", "weight comp/pess 4x"),
       ("All of the above", "", "joint/all pess"), None,
       ("Speculative decoding", r"2$\times$ faster rollouts", "decode/opt 2x"), ("FP8", r"1.5$\times$ faster rollouts", "FP8/opt 1.5x"),
       ("Weight compression", r"16$\times$ $\rightarrow$ 80$\times$", "weight comp/opt 80x"), ("Maximum staleness $k$", r"2 $\rightarrow$ 16", "staleness/opt k=16"),
       ("All of the above", "", "joint/all opt")]
def table(model):
    M = MODELS[model]; U = 10.0 ** M["unit"]; rows = mc(model); g = lambda x: gpus(x).replace("–", "--")
    cols = M["cols"]; n = 4 + len(cols); L = []
    def line(a, b, case, bold=False):
        c = CASES[M["pre"] + case]; cells = [a, b, num(float(c["ceiling"]) / U), f"{float(c['steps'])/1e3:.0f}k", *(g(c[f"gpus_{x}"]) for x, _ in cols)]
        L.append(" & ".join(rf"\textbf{{{x}}}" if bold and x else x for x in cells) + r" \\")
    sec = lambda t: L.append(rf"\addlinespace" + "\n" + rf"\multicolumn{{{n}}}{{@{{}}l}}{{\emph{{{t}}}}} \\")
    line("Default", "", "default", True); sec("Pessimistic for the evader")
    for r in TAB:
        if r is None: sec("Optimistic for the evader")
        else: line(*r, bold=r[0].startswith("All"))
    sec("Workload")
    for a, b, c in (("Response length", r"20k $\rightarrow$ 10k", "length/10k"), ("", r"20k $\rightarrow$ 50k", "length/50k"),
                    ("Oversampling ratio", r"1.5 $\rightarrow$ 1", "omega/1"), ("", r"1.5 $\rightarrow$ 3", "omega/3")): line(a, b, c)
    sec(r"Monte Carlo: median and 90\% range, or share of draws that reach the budget")
    for s, a in (("A", "Efficiencies (MFU, HBM, decoding, link)"), ("B", r"\quad + compression, staleness, FP8, speculative"), ("C", r"\quad + workload")):
        c, st = pct(rows, s, "ceiling")[0], pct(rows, s, "steps")[0]
        L.append(rf"\multicolumn{{2}}{{@{{}}l}}{{{a}}} & {num(c[2]/U)} ({num(c[0]/U)}--{num(c[4]/U)}) & {st[2]/1e3:.0f}k ({st[0]/1e3:.0f}--{st[4]/1e3:.0f}k) & "
                 + " & ".join(rf"{share(rows, s, float(x)):.0%}".replace("%", r"\%") for x, _ in cols) + r" \\")
    return "\n".join(L)

def workloads():
    g = lambda x: gpus(x).replace("–", "--"); L = []
    for pre, name in (("", "Llama-3.1-405B (dense)"), ("moe/", "Llama 4 402B (17B active parameters)")):
        L.append((r"\addlinespace" + "\n" if L else "") + rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{name}}}}} \\")
        for lab, a, b in (("20k response (default)", "default", "comp 80x"), ("50k response", "length/50k", "50k 80x"),
                          ("40k context + 10k response", "40k context + 10k", "40k context + 10k 80x")):
            for l, n, k in ((lab, a, 16), ("", b, 80)):
                c = CASES[pre + n]; L.append(rf"{l} & {k}$\times$ & {num(float(c['ceiling'])/1e26)} & {float(c['steps'])/1e3:.0f}k & {g(c['gpus_1e25'])} & {g(c['gpus_2.5e26'])} \\")
    return "\n".join(L)

def check_figure():
    """The dense cases must equal figure 4a's (results/tables/4a.csv): the two are computed by separate code."""
    fig = {r["row"]: r for r in csv.DictReader(open(ROOT / "results/tables/4a.csv", encoding="utf-8"))}
    pairs = [("MFU: halved", "lo", "mfu/pess"), ("Usable HBM: 85%", "lo", "hbm/pess"), ("Decoding speed: 0.5× / 2×", "lo", "decode/pess 0.5x"),
             ("Decoding speed: 0.5× / 2×", "hi", "decode/opt 2x"), ("Link utilisation: 70%", "lo", "link/pess 70%"),
             ("Weight compression: 4× / 80×", "lo", "weight comp/pess 4x"), ("Weight compression: 4× / 80×", "hi", "weight comp/opt 80x"),
             ("Gradient compression: 50×", "lo", "grad comp/pess 50x"), ("Maximum staleness: 1 / 16", "lo", "staleness/pess k=1"),
             ("Maximum staleness: 1 / 16", "hi", "staleness/opt k=16"), ("FP8: 1.5× faster rollouts", "hi", "FP8/opt 1.5x"),
             ("All pessimistic / all optimistic", "lo", "joint/all pess"), ("All pessimistic / all optimistic", "hi", "joint/all opt"),
             ("Response length: 10k / 50k", "lo", "length/10k"), ("Response length: 10k / 50k", "hi", "length/50k"),
             ("Oversampling ratio: 1 / 3", "lo", "omega/1"), ("Oversampling ratio: 1 / 3", "hi", "omega/3")]
    for row, side, case in pairs:
        a, b = float(fig[row][side]), float(CASES[case]["ceiling"])
        assert abs(a / b - 1) < 1e-3, f"{row} {side}: figure {a:.4g}, table {b:.4g}"
    print(f"{len(pairs)} dense cases match figure 4a")

if __name__ == "__main__":
    check_figure()
    (R / "tables.tex").write_text("".join(f"%%% BEGIN {m}\n{table(m)}\n%%% END {m}\n" for m in MODELS) + f"%%% BEGIN workloads\n{workloads()}\n%%% END workloads\n", encoding="utf-8")
    for m in MODELS:
        rows = mc(m)
        for s, _ in SETS:
            c = pct(rows, s, "ceiling"); print(m, s, "ceiling 5/25/50/75/95", np.round(c[0] / 1e26, 3), {b: f"{share(rows, s, b):.0%}" for b in (1e25, 2.5e25, 2.5e26)})
            sub = [r for r in rows if r["set"] == s]; rank = lambda v: np.argsort(np.argsort(v)); names = [k for k in list(rows[0])[1:] if k not in ("set", "ceiling", "steps", "gpus", "bottleneck") and sub[0][k] != ""]
            print("   rank corr", {k: round(float(np.corrcoef(rank([float(r[k]) for r in sub]) if k not in ("fp8", "spec_dec") else [float(r[k]) for r in sub], rank(c[1]))[0, 1]), 2) for k in names})
