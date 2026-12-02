"""Regenerate Figures 1 and 2 from the benchmark summary.

Usage:  python make_figures.py [results_directory] [output_directory]
        (defaults: ../results and ../figures_regenerated)
Requires matplotlib (optional dependency).
"""
import sys, json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
res = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "results"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "figures_regenerated"
out.mkdir(parents=True, exist_ok=True)
summary = json.loads((res / "statistical_summary.json").read_text())["summary"]
sizes = sorted(int(k) for k in summary)

fig, ax = plt.subplots(figsize=(8, 4.4))
ax.plot(sizes, [summary[str(m)]["median_exact_ms"] for m in sizes], "o-", label="Exact rational partition")
ax.plot(sizes, [summary[str(m)]["median_milp_end_to_end_ms"] for m in sizes], "s-", label="Direct score-inequality MILP (HiGHS)")
ax.set_yscale("log"); ax.set_xticks(sizes)
ax.set_xlabel("Number of actions"); ax.set_ylabel("Median end-to-end time (ms, log scale)")
ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
fig.savefig(out / "figure_1_runtime.png", dpi=200); plt.close(fig)

feasible = [summary[str(m)]["feasible_n"] for m in sizes]
total = [summary[str(m)]["n"] for m in sizes]
fig, ax = plt.subplots(figsize=(8, 4.2))
pos = range(len(sizes))
ax.bar(pos, feasible, label="Feasible")
ax.bar(pos, [t - f for t, f in zip(total, feasible)], bottom=feasible, label="Infeasible")
ax.set_xticks(list(pos)); ax.set_xticklabels(sizes)
ax.set_xlabel("Number of actions"); ax.set_ylabel("Number of instances"); ax.legend(); fig.tight_layout()
fig.savefig(out / "figure_2_feasibility.png", dpi=200); plt.close(fig)
print("wrote", out)
