"""Generate publication-grade Dengue DENV-2 benchmark figure from results/dengue/dengue_summary.csv."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("d:/SL Project")
OUT_DIR = ROOT / "SLGroup_14" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "results" / "dengue" / "dengue_summary.csv")

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.edgecolor"] = "#334155"
plt.rcParams["axes.linewidth"] = 0.8

models = ["rf", "svm", "hybrid", "gcn", "mat"]
labels = ["RF\n(ECFP4)", "Tanimoto\nSVM", "ECFP+MAT\nHybrid\n(306k)", "GCN\n(14k)", "MAT\n(44k)"]
colors = ["#64748B", "#475569", "#2563EB", "#0D9488", "#1D4ED8"]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300, sharey=True)
metrics = [("roc_auc", "ROC-AUC (Mean ± 95% CI)"), ("pr_auc", "PR-AUC (Mean ± 95% CI)")]
x = np.arange(len(models))
w = 0.36

for ax, (metric, ylabel) in zip(axes, metrics):
    sub = df[df["metric"] == metric]
    for idx, (split, hatch, alpha, offset, sname) in enumerate([
        ("random", "", 0.92, -w / 2, "Random 5-Fold CV"),
        ("scaffold", "//", 0.55, w / 2, "Bemis-Murcko Scaffold CV"),
    ]):
        means, yerr_lo, yerr_hi = [], [], []
        for m in models:
            row = sub[(sub["model"] == m) & (sub["split"] == split)].iloc[0]
            means.append(row["mean"])
            yerr_lo.append(row["mean"] - row["ci95_low"])
            yerr_hi.append(row["ci95_high"] - row["mean"])
        bars = ax.bar(
            x + offset, means, width=w,
            color=colors, alpha=alpha, edgecolor="#0F172A", linewidth=0.7,
            hatch=hatch, label=sname if metric == "roc_auc" else None, zorder=3
        )
        ax.errorbar(
            x + offset, means, yerr=[yerr_lo, yerr_hi],
            fmt="none", ecolor="#0F172A", elinewidth=1.0, capsize=3, zorder=4
        )
        for bx, val in zip(x + offset, means):
            ax.text(bx, val + 0.022, f"{val:.3f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#0F172A")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.65, 1.01)
    ax.set_ylabel(ylabel, fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axes[0].set_title("(A) Dengue DENV-2 Classification: ROC-AUC", fontsize=9.5, fontweight="bold", pad=10)
axes[1].set_title("(B) Dengue DENV-2 Precision-Recall: PR-AUC", fontsize=9.5, fontweight="bold", pad=10)
axes[0].legend(loc="lower left", frameon=True, fontsize=7.5)

fig.suptitle("Dengue Virus Type 2 (CHEMBL613966, n=912) — Compact Model Benchmark (15 Folds/Split)", fontsize=10.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(OUT_DIR / "fig_dengue_benchmark.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_dengue_benchmark.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Copy key Tier-1/Tier-2 empirical figures to SLGroup_14/figures/
for fname in [
    "fig_ablations.png",
    "fig_generalization_gap.png",
    "fig_pretrained_vs_scratch.png",
    "fig_attention_heads_bbbp_random.png",
]:
    src = ROOT / "results" / "figures" / fname
    if src.exists():
        shutil.copy2(src, OUT_DIR / fname)
print("Saved fig_dengue_benchmark.pdf/.png and copied 4 empirical figures.")
