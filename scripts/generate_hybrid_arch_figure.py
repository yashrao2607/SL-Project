"""Generate publication-grade vector architecture diagram for the Compact ECFP+MAT Late-Fusion Hybrid."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path("d:/SL Project/SLGroup_14/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

fig, ax = plt.subplots(figsize=(11.0, 4.4), dpi=300)
ax.set_xlim(0, 11.0)
ax.set_ylim(0, 4.4)
ax.axis("off")

def box(x, y, w, h, title, sub="", fc="#F8FAFC", ec="#334155", tc="#0F172A", lw=1.2, title_fs=8.5, sub_fs=7.0):
    p = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.10",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2
    )
    ax.add_patch(p)
    if sub:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=3)
        ax.text(x + w / 2, y + h * 0.30, sub, ha="center", va="center", fontsize=sub_fs, color="#334155", zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=title_fs, fontweight="bold", color=tc, zorder=3)

def arrow(x1, y1, x2, y2, col="#334155"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=col, lw=1.4, shrinkA=2, shrinkB=2), zorder=4)

# Title
ax.text(5.5, 4.18, "Compact ECFP+MAT Late-Fusion Hybrid Architecture (306,561 Trainable Parameters)",
        ha="center", va="center", fontsize=11, fontweight="bold", color="#0F172A")

# Input Molecule
box(0.2, 1.55, 1.45, 1.15, "Input Molecule\n(SMILES)", "DENV-2 / ADMET\n(<=100 Heavy Atoms)", fc="#EFF6FF", ec="#1D4ED8")

# Branch 1 (Top): MAT Geometric/Graph Encoder
box(2.15, 2.55, 2.05, 1.10, "Graph & 3D Geometry", "X: (N+1)x28 Atom Feats\nA_norm (2D) + D (3D ETKDG)", fc="#F0FDFA", ec="#0D9488")
box(4.65, 2.55, 2.05, 1.10, "Compact MAT Encoder", "N=2 Layers, d=64, h=4 Heads\n(44,161 Params)", fc="#DBEAFE", ec="#2563EB")
box(7.15, 2.55, 1.45, 1.10, "Masked Mean\nPooling", "g_MAT in R^64\n(Excl. Dummy/Pad)", fc="#EFF6FF", ec="#2563EB")

# Branch 2 (Bottom): ECFP4 Fingerprint Projection
box(2.15, 0.55, 2.05, 1.10, "Morgan Fingerprint", "ECFP4 (Radius 2)\n2,048-bit Binary Vector", fc="#FEFCE8", ec="#CA8A04")
box(4.65, 0.55, 2.05, 1.10, "Dense Projection", "Linear(2048 -> 128) + ReLU\n+ Dropout (262,272 Params)", fc="#FEF3C7", ec="#D97706")
box(7.15, 0.55, 1.45, 1.10, "Pharmacophore\nEmbedding", "h_ECFP in R^128", fc="#FFFBEB", ec="#D97706")

# Fusion & Output
box(9.05, 1.55, 0.90, 1.15, "Concat\n[g || h]", "R^192\n(64 + 128)", fc="#F3E8FF", ec="#7C3AED")
box(10.20, 1.55, 0.70, 1.15, "Linear\nHead", "192 -> 1\nSigmoid", fc="#DCFCE7", ec="#15803D")

# Arrows
arrow(1.70, 2.35, 2.10, 3.05, "#0D9488")
arrow(1.70, 1.90, 2.10, 1.15, "#CA8A04")

arrow(4.25, 3.10, 4.60, 3.10, "#2563EB")
arrow(6.75, 3.10, 7.10, 3.10, "#2563EB")

arrow(4.25, 1.10, 4.60, 1.10, "#D97706")
arrow(6.75, 1.10, 7.10, 1.10, "#D97706")

arrow(8.65, 3.05, 9.02, 2.35, "#7C3AED")
arrow(8.65, 1.15, 9.02, 1.90, "#7C3AED")
arrow(10.00, 2.12, 10.16, 2.12, "#15803D")

# Footer note
ax.text(5.5, 0.14, "Note: MAT's native generator is replaced by Identity(); both branches are trained end-to-end with Adam (lr=1e-3, wd=1e-4, grad clip=5.0).",
        ha="center", va="center", fontsize=7.5, style="italic", color="#475569")

plt.tight_layout()
fig.savefig(OUT_DIR / "fig_hybrid_architecture.pdf", bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_hybrid_architecture.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("Saved fig_hybrid_architecture.pdf/.png")
