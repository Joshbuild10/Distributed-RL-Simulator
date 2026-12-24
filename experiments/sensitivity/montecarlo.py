"""Export the Monte Carlo behind figure 4a, draw by draw, for the dense and MoE models. The ranges, draws and solver
calls are analysis/figures/sensitivity.py's; solved points are shared with the main results through .cache/.

    python experiments/sensitivity/montecarlo.py [dense|moe]     # -> results/montecarlo_<model>.csv
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from analysis.figures.sensitivity import SETS, monte_carlo
from analysis.scenarios import Options

if __name__ == "__main__":
    for model, over in (("dense", ()), ("moe", (("model", "Llama4-402B-A17B"),))):
        if len(sys.argv) > 1 and model not in sys.argv[1:]: continue
        o = Options(over=over)
        d = pd.concat([monte_carlo(o, names).assign(set=s) for s, names in zip("ABC", SETS.values())])
        d = d.rename(columns={"value": "ceiling"}).rename_axis("draw").reset_index()
        d.to_csv(Path(__file__).resolve().parent / f"results/montecarlo_{model}.csv", index=False)
        print(model, len(d), "draws,", int((d.ceiling == 0).sum()), "failed")
