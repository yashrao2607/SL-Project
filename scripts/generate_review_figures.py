"""Generate publication-grade figures for the DSC4804 Group 14 Literature Review.
Outputs both PDF (vector) and PNG (raster) to SLGroup_14/figures/.
"""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = Path("d:/SL Project/SLGroup_14/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["mathtext.fontset"] = "dejavusans"

# --------------------------------------------------------------------------------------
# FIGURE 1: Evolution of Molecular Machine Learning
# --------------------------------------------------------------------------------------
def draw_fig1():
    fig, ax = plt.subplots(figsize=(10.5, 3.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    stages = [
        {"x": 0.3, "w": 2.1, "title": "Classical QSAR\n& Descriptors", "sub": "1D/2D properties\n(MW, LogP, TPSA)\nLinear/kernel models", "col": "#E2E8F0", "edge": "#64748B"},
        {"x": 2.8, "w": 2.1, "title": "Circular\nFingerprints", "sub": "ECFP4 / Morgan\nFixed binary vectors\nRandom Forest, SVM", "col": "#DBEAFE", "edge": "#3B82F6"},
        {"x": 5.3, "w": 2.1, "title": "Graph Neural\nNetworks (GNN)", "sub": "Atoms as nodes, bonds\n1-hop message passing\nGCN, MPNN, D-MPNN", "col": "#FEF3C7", "edge": "#F59E0B"},
        {"x": 7.8, "w": 2.4, "title": "Molecule Attention\nTransformer (MAT)", "sub": "All-to-all attention\nFused graph topology\n+ 3D Euclidean distance", "col": "#DCFCE7", "edge": "#10B981"}
    ]

    for s in stages:
        rect = patches.FancyBboxPatch((s["x"], 0.4), s["w"], 2.4, boxstyle="round,pad=0.1,rounding_size=0.15",
                                     facecolor=s["col"], edgecolor=s["edge"], linewidth=1.8)
        ax.add_patch(rect)
        ax.text(s["x"] + s["w"]/2, 2.3, s["title"], ha="center", va="top", fontsize=10.5, fontweight="bold", color="#0F172A")
        ax.text(s["x"] + s["w"]/2, 1.1, s["sub"], ha="center", va="center", fontsize=8.5, color="#334155", linespacing=1.3)

    for i in range(len(stages)-1):
        x_start = stages[i]["x"] + stages[i]["w"] + 0.08
        x_end = stages[i+1]["x"] - 0.08
        ax.annotate("", xy=(x_end, 1.6), xytext=(x_start, 1.6),
                    arrowprops=dict(arrowstyle="->,head_width=0.35,head_length=0.45", lw=1.8, color="#475569"))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "molecular_ml_evolution.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "molecular_ml_evolution.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Fig 1 generated successfully.")

# --------------------------------------------------------------------------------------
# FIGURE 2: MAT Architecture
# --------------------------------------------------------------------------------------
def draw_fig2():
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.8)
    ax.axis("off")

    # Input column
    rect_in = patches.FancyBboxPatch((0.2, 1.0), 2.2, 2.8, boxstyle="round,pad=0.1,rounding_size=0.12",
                                     facecolor="#F1F5F9", edgecolor="#64748B", linewidth=1.5)
    ax.add_patch(rect_in)
    ax.text(1.3, 3.5, "Input Molecule", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.text(1.3, 2.8, "• Canonical SMILES\n• 28-d Atom Feats ($X$)\n• Adjacency ($A$)\n• ETKDG 3D Conformer\n• Distance Matrix ($D$)",
            ha="center", va="center", fontsize=8.5, color="#334155", linespacing=1.4)

    # Multi-head attention component
    rect_att = patches.FancyBboxPatch((3.0, 0.4), 4.4, 4.0, boxstyle="round,pad=0.12,rounding_size=0.15",
                                      facecolor="#EFF6FF", edgecolor="#2563EB", linewidth=1.8)
    ax.add_patch(rect_att)
    ax.text(5.2, 4.15, "MAT Multi-Head Attention Fusion", ha="center", va="center", fontsize=11, fontweight="bold", color="#1E3A8A")

    sub_terms = [
        {"x": 3.3, "y": 2.6, "w": 3.8, "h": 0.9, "t": r"Learned Self-Attention: $\lambda_a \cdot \mathrm{softmax}(QK^T / \sqrt{d_k})$", "c": "#DBEAFE", "b": "#3B82F6"},
        {"x": 3.3, "y": 1.55, "w": 3.8, "h": 0.9, "t": r"3D Euclidean Distance Kernel: $\lambda_d \cdot g(D)$", "c": "#FEF3C7", "b": "#D97706"},
        {"x": 3.3, "y": 0.5, "w": 3.8, "h": 0.9, "t": r"Normalized Adjacency Matrix: $\lambda_g \cdot A_{\mathrm{norm}}$", "c": "#DCFCE7", "b": "#059669"}
    ]
    for st in sub_terms:
        r = patches.FancyBboxPatch((st["x"], st["y"]), st["w"], st["h"], boxstyle="round,pad=0.08,rounding_size=0.1",
                                   facecolor=st["c"], edgecolor=st["b"], linewidth=1.3)
        ax.add_patch(r)
        ax.text(st["x"] + st["w"]/2, st["y"] + st["h"]/2, st["t"], ha="center", va="center", fontsize=9, fontweight="bold", color="#0F172A")

    # Arrow from Input to Attention
    ax.annotate("", xy=(3.0, 2.4), xytext=(2.4, 2.4),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", lw=1.8, color="#475569"))

    # Encoder & Readout
    rect_enc = patches.FancyBboxPatch((8.0, 1.0), 2.2, 2.8, boxstyle="round,pad=0.1,rounding_size=0.12",
                                      facecolor="#F8FAFC", edgecolor="#475569", linewidth=1.5)
    ax.add_patch(rect_enc)
    ax.text(9.1, 3.5, "Encoder & Head", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.text(9.1, 2.4, "• LayerNorm + Res\n• Positionwise FFN\n• Masked Mean Pool\n• Linear Readout Head\n\nOutput: $\hat{y}$ (clf / reg)",
            ha="center", va="center", fontsize=8.5, color="#334155", linespacing=1.3)

    # Arrow from Attention to Encoder
    ax.annotate("", xy=(8.0, 2.4), xytext=(7.4, 2.4),
                arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", lw=1.8, color="#475569"))

    # Ablation label
    ax.text(5.2, 0.15, r"$\lambda_a + \lambda_d + \lambda_g = 1$  |  Ablations: NoGraph ($\lambda_g=0$), NoDistance ($\lambda_d=0$), NoAttention ($\lambda_a=0$)",
            ha="center", va="center", fontsize=8.2, style="italic", color="#475569")

    plt.tight_layout()
    fig.savefig(OUT_DIR / "mat_architecture.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "mat_architecture.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Fig 2 generated successfully.")

# --------------------------------------------------------------------------------------
# FIGURE 3: Experimental Pipeline
# --------------------------------------------------------------------------------------
def draw_fig3():
    fig, ax = plt.subplots(figsize=(10.5, 4.2), dpi=300)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.2)
    ax.axis("off")

    boxes = [
        {"x": 0.2, "y": 1.2, "w": 2.0, "h": 2.3, "title": "Data Pipeline", "sub": "7 Benchmark Tasks\nSalt stripping\nDeduplication\nETKDG conformers\nOriginal unit recovery", "c": "#F1F5F9", "b": "#64748B"},
        {"x": 2.6, "y": 1.2, "w": 2.3, "h": 2.3, "title": "5x5 Partitions", "sub": "Seeds: 42, 123, 456, 789, 1011\n• Random Stratified 5-Fold\n• Bemis-Murcko Scaffold 5-Fold\n(Acyclic molecule fix)\n72% Tr / 8% Val / 20% Te", "c": "#EDE9FE", "b": "#8B5CF6"},
        {"x": 5.3, "y": 0.8, "w": 2.4, "h": 2.7, "title": "Model Grid (Tier 1 & 2)", "sub": "• RF (ECFP4)\n• Tanimoto-SVM/SVR\n• GCN (PyG)\n• MAT (Scratch)\n• 3 Invariant Ablations\n• ECFP+MAT Hybrid\n• Pretrained MAT (42M)", "c": "#E0E7FF", "b": "#4F46E5"},
        {"x": 8.1, "y": 1.2, "w": 2.2, "h": 2.3, "title": "Rigorous Statistics", "sub": "2,940 Total Runs\n• Paired t-tests\n• Wilcoxon signed-rank\n• Holm-Bonferroni correction\n• Welch Generalization Gap\n• 542 Automated Checks", "c": "#DCFCE7", "b": "#10B981"}
    ]

    for b in boxes:
        r = patches.FancyBboxPatch((b["x"], b["y"]), b["w"], b["h"], boxstyle="round,pad=0.1,rounding_size=0.12",
                                   facecolor=b["c"], edgecolor=b["b"], linewidth=1.5)
        ax.add_patch(r)
        ax.text(b["x"] + b["w"]/2, b["y"] + b["h"] - 0.35, b["title"], ha="center", va="center", fontsize=10, fontweight="bold", color="#0F172A")
        ax.text(b["x"] + b["w"]/2, b["y"] + (b["h"] - 0.4)/2, b["sub"], ha="center", va="center", fontsize=8.2, color="#334155", linespacing=1.3)

    for i in range(len(boxes)-1):
        x1 = boxes[i]["x"] + boxes[i]["w"] + 0.05
        x2 = boxes[i+1]["x"] - 0.05
        ax.annotate("", xy=(x2, 2.35), xytext=(x1, 2.35),
                    arrowprops=dict(arrowstyle="->,head_width=0.3,head_length=0.4", lw=1.6, color="#475569"))

    plt.tight_layout()
    fig.savefig(OUT_DIR / "experimental_pipeline.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "experimental_pipeline.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Fig 3 generated successfully.")

# --------------------------------------------------------------------------------------
# FIGURE 4: Random vs Scaffold Partitioning & Acyclic Fix
# --------------------------------------------------------------------------------------
def draw_fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)
    ax1.set_xlim(0, 5)
    ax1.set_ylim(0, 4)
    ax1.axis("off")
    ax2.set_xlim(0, 5)
    ax2.set_ylim(0, 4)
    ax2.axis("off")

    # Panel 1: Split Type Concepts
    r1 = patches.FancyBboxPatch((0.2, 0.4), 4.6, 3.2, boxstyle="round,pad=0.1,rounding_size=0.12",
                                facecolor="#F8FAFC", edgecolor="#64748B", linewidth=1.5)
    ax1.add_patch(r1)
    ax1.text(2.5, 3.3, "Evaluation Split Regimes", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.text(2.5, 2.2, "Random Split (i.i.d.):\n• Shuffles all molecules uniformly\n• Shares core scaffolds across Train & Test\n• Optimistic performance estimates\n\nBemis-Murcko Scaffold Split (OOD):\n• Strips sidechains to core ring frameworks\n• Test scaffolds NEVER seen during training\n• Realistic out-of-distribution evaluation",
             ha="center", va="center", fontsize=8.5, color="#334155", linespacing=1.35)

    # Panel 2: Acyclic Molecule Bug & Solution
    r2 = patches.FancyBboxPatch((0.2, 0.4), 4.6, 3.2, boxstyle="round,pad=0.1,rounding_size=0.12",
                                facecolor="#FEF2F2", edgecolor="#EF4444", linewidth=1.5)
    ax2.add_patch(r2)
    ax2.text(2.5, 3.3, "The Acyclic Grouping Fix", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#991B1B")
    ax2.text(2.5, 2.1, "Standard Scaffold Assignment Flaw:\n• Ring-free molecules yield empty string (\"\")\n• All acyclic molecules collapse into Fold 0\n• Severely skews fold balance (e.g., FreeSolv)\n\nGroup 14 Algorithmic Solution:\n• Each acyclic molecule: group = 'acyclic:{i}'\n• Large groups placed first, greedy fill\n• Guaranteed fold balance + scaffold disjointness",
             ha="center", va="center", fontsize=8.5, color="#334155", linespacing=1.35)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "scaffold_split.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "scaffold_split.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Fig 4 generated successfully.")

if __name__ == "__main__":
    draw_fig1()
    draw_fig2()
    draw_fig3()
    draw_fig4()
    print("All review figures successfully created in SLGroup_14/figures/")
