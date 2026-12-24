# Sensitivity of the maximum RL compute

The data behind the paper's sensitivity tables. The charts are 4a to 4d of the main results
(`analysis/figures/sensitivity.py`), which also defines the tested ranges and the Monte Carlo.

Everything uses the decentralised threat model at the full 65,536 batch, a 1.5M H100 stock and 180 days, so a budget is
reachable exactly when the maximum exceeds it.

| file | what it does |
|---|---|
| `cases.py` | each assumption alone, joint cases, longer responses and contexts, for Llama-3.1-405B and Llama 4 402B -> `results/cases.csv` |
| `montecarlo.py` | every Monte Carlo draw behind 4a, for both models -> `results/montecarlo_{dense,moe}.csv` |
| `tables.py` | the paper's LaTeX tables -> `results/tables.tex`; prints percentiles and rank correlations, and checks the dense cases against 4a |

To refresh after a model change, from the repo root:

```bash
python -m analysis build
python experiments/sensitivity/cases.py
python experiments/sensitivity/montecarlo.py
python -X utf8 experiments/sensitivity/tables.py
```

The MoE version of 4a: `python -m analysis build sensitivity_ranges --set model=Llama4-402B-A17B --out DIR`.
