"""Compile the DSC4804 Group 14 Literature Review into SLgroup_14.PDF using headless Edge with LaTeX styling.
Ensures the student has the final ready-to-submit SLgroup_14.PDF right in the SLGroup_14/ directory.
"""
import subprocess
import os
import time
from pathlib import Path

BASE_DIR = Path("d:/SL Project/SLGroup_14")
EDGE_PATH = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
OUTPUT_PDF = BASE_DIR / "SLgroup_14.PDF"
HTML_PATH = BASE_DIR / "SLgroup_14_render.html"

# Extract HTML content from LaTeX or write formatted two-column layout
HTML_CONTENT = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>From Topological Fingerprints to Geometric Attention</title>
<!-- KaTeX for exact LaTeX math typography -->
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.8/dist/contrib/auto-render.min.js"
    onload="renderMathInElement(document.body, {delimiters: [{left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}]});"></script>
<style>
  @page {
    size: A4;
    margin: 18mm 14mm 18mm 14mm;
  }
  body {
    font-family: "Times New Roman", Times, "Nimbus Roman No9 L", serif;
    font-size: 9.6pt;
    line-height: 1.36;
    color: #0F172A;
    margin: 0;
    padding: 0;
    text-align: justify;
    text-justify: inter-word;
  }
  .header-meta {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 7.5pt;
    color: #475569;
    text-align: center;
    border-bottom: 0.6pt solid #CBD5E1;
    padding-bottom: 3px;
    margin-bottom: 10px;
    letter-spacing: 0.3px;
    font-weight: 500;
  }
  .article-title {
    font-size: 15.5pt;
    font-weight: bold;
    text-align: center;
    line-height: 1.25;
    margin: 6px 0 10px 0;
    color: #0F172A;
  }
  .author-block {
    text-align: center;
    font-size: 9pt;
    margin-bottom: 12px;
    line-height: 1.3;
  }
  .author-names {
    font-weight: bold;
    font-size: 9.8pt;
    color: #0F172A;
  }
  .author-affil {
    color: #334155;
    font-size: 8.2pt;
    margin-top: 3px;
  }
  .abstract-box {
    margin: 0 auto 14px auto;
    width: 96%;
    font-size: 8.6pt;
    line-height: 1.32;
    padding: 7px 0;
    border-top: 0.8pt solid #334155;
    border-bottom: 0.8pt solid #334155;
  }
  .abstract-box b {
    font-family: -apple-system, BlinkMacSystemFont, sans-serif;
    letter-spacing: 0.4px;
  }
  .keywords {
    margin-top: 5px;
    font-size: 8pt;
    color: #1E293B;
  }
  .two-column-wrapper {
    column-count: 2;
    column-gap: 6.5mm;
    column-rule: 0.2pt solid #E2E8F0;
  }
  h1 {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 10pt;
    text-transform: uppercase;
    letter-spacing: 0.4px;
    margin: 12px 0 4px 0;
    border-bottom: 0.6pt solid #334155;
    padding-bottom: 2px;
    break-after: avoid;
    color: #0F172A;
  }
  h2 {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 9.2pt;
    font-weight: bold;
    margin: 9px 0 3px 0;
    break-after: avoid;
    color: #1E293B;
  }
  p {
    margin: 0 0 5px 0;
    text-indent: 1.4em;
  }
  p.no-indent {
    text-indent: 0;
  }
  .figure-span {
    column-span: all;
    margin: 10px 0 8px 0;
    text-align: center;
    page-break-inside: avoid;
  }
  .figure-span img {
    max-width: 100%;
    height: auto;
    border: 0.4pt solid #CBD5E1;
    border-radius: 2px;
  }
  .caption {
    font-size: 8pt;
    line-height: 1.28;
    color: #1E293B;
    text-align: justify;
    margin-top: 4px;
    padding: 0 4px;
  }
  .table-span {
    column-span: all;
    margin: 10px 0;
    page-break-inside: avoid;
  }
  table {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.6pt;
    line-height: 1.22;
    margin-top: 3px;
  }
  th, td {
    padding: 3px 5px;
    text-align: center;
  }
  th {
    border-top: 1.1pt solid #0F172A;
    border-bottom: 0.5pt solid #0F172A;
    font-weight: bold;
    color: #0F172A;
  }
  tr.subhead td {
    border-top: 0.4pt solid #94A3B8;
    border-bottom: 0.4pt solid #94A3B8;
    font-style: italic;
    background-color: #F8FAFC;
    text-align: left;
    font-weight: 600;
  }
  tr.bottom-rule td {
    border-bottom: 1.1pt solid #0F172A;
  }
  .equation {
    text-align: center;
    margin: 5px 0;
    font-size: 9.2pt;
  }
  .references {
    font-size: 7.6pt;
    line-height: 1.28;
    padding-left: 1.4em;
    margin-top: 4px;
  }
  .references li {
    margin-bottom: 3.5px;
    text-indent: -1.4em;
    padding-left: 1.4em;
  }
</style>
</head>
<body>

<div class="header-meta">
  DSC4804 STATISTICAL LEARNING &bull; SCHOOL OF ENGINEERING &amp; TECHNOLOGY &bull; GROUP 14 PROJECT LITERATURE REVIEW
</div>

<div class="article-title">
  From Topological Fingerprints to Geometric Attention:<br>A Statistical Evaluation of Structural Representations for Molecular Property Prediction
</div>

<div class="author-block">
  <div class="author-names">
    Yash Yadav<sup>1,*</sup>, &nbsp; Kartavya Dev<sup>1,&dagger;</sup>, &nbsp; Akshat Nagori<sup>1,&Dagger;</sup>
  </div>
  <div class="author-affil">
    <sup>1</sup>School of Engineering &amp; Technology, Department of Data Science<br>
    <sup>*</sup>Team Lead &amp; Deep Learning Architect (230C2030225) &nbsp;&bull;&nbsp;
    <sup>&dagger;</sup>Data Engineering &amp; Featurisation (230C2030214) &nbsp;&bull;&nbsp;
    <sup>&Dagger;</sup>Statistical Learning &amp; Baselines (230C2030243)
  </div>
</div>

<div class="abstract-box">
  <b>ABSTRACT</b> &mdash;
  Predicting absorption, distribution, metabolism, excretion, and toxicity (ADMET) endpoints directly from molecular topology is a cornerstone of computer-aided drug design. Although recent research has prioritized geometry-augmented molecular transformers&mdash;notably the Molecule Attention Transformer (MAT)&mdash;the empirical origins of their reported predictive power remain insufficiently characterized. In particular, existing literature frequently conflates multi-million compound self-supervised pretraining with architectural inductive bias, relies on optimistic random cross-validation splits, and omits isolated single-term ablations of 3D geometry. Here, we present a systematic statistical literature review and benchmark evaluation comparing circular fingerprints (Random Forest, Tanimoto-SVM), Graph Convolutional Networks (GCN), faithful re-implementations of MAT, three invariant single-term ablations (MAT-NoGraph, MAT-NoDistance, MAT-NoAttention), an ECFP+MAT late-fusion hybrid, and large-scale pretrained checkpoints across seven MoleculeNet tasks. Evaluated over 25 paired cross-validation folds under both random and Bemis-Murcko scaffold splits (2,940 total runs), our findings show that while learned self-attention is essential ($p &lt; 0.001$), calculating explicit 3D Euclidean distances from static conformers yields no statistically significant performance gains over topological graph priors. Furthermore, classical models consistently outperform scratch transformers on bioactivity classification, whereas MAT excels at thermodynamic regressions. An ECFP+MAT hybrid effectively bridges this divide, establishing a pragmatic strategy for data-scarce molecular property screening.
  <div class="keywords">
    <b>Keywords:</b> Molecular Property Prediction, Molecule Attention Transformer, Extended-Connectivity Fingerprints, Bemis-Murcko Scaffold Split, Graph Neural Networks, Ablation Analysis.
  </div>
</div>

<div class="two-column-wrapper">

<h1>1. Introduction</h1>
<p class="no-indent">
Identifying promising drug candidates in early-stage pharmaceutical discovery requires screening vast chemical libraries across complex pharmacokinetic and safety criteria, broadly termed ADMET (Absorption, Distribution, Metabolism, Excretion, and Toxicity) [1]. Because wet-lab biochemical assays are throughput-constrained and resource-intensive, computational virtual screening serves as an essential preliminary filter to discard molecules with poor solubility, metabolic instability, or receptor binding liabilities before chemical synthesis [2].
</p>
<p>
For decades, quantitative structure-activity relationship (QSAR) modeling relied on engineered chemical representations. These include tabular physicochemical descriptors (such as molecular weight, polar surface area, and lipophilicity) and circular topological fingerprints, most notably Extended-Connectivity Fingerprints (ECFP) [3]. When paired with non-linear machine learning algorithms such as Random Forest (RF) [2] or Support Vector Machines (SVM) equipped with similarity kernels [4], classical QSAR achieved widespread adoption due to its robustness, computational efficiency, and resilience to overfitting on small experimental datasets.
</p>
<p>
The emergence of deep learning catalyzed a paradigm shift toward representation learning, where features are extracted directly from molecular topology rather than fixed heuristic rules. Molecules are naturally represented as attributed graphs, where atoms serve as vertices and covalent bonds serve as edges. Graph Convolutional Networks (GCN) [5] and Message Passing Neural Networks (MPNN) [6] introduced localized neighborhood aggregation schemes that compute permutation-invariant molecular embeddings. Although GNNs capture topological connectivity effectively, standard message passing is constrained by the graph diameter. Deep stacks of graph convolutions frequently encounter over-smoothing, in which node representations converge to indistinguishable vectors, and information flow between distant functional groups remains constrained.
</p>
<p>
To address these limitations, researchers adapted the Transformer architecture [7] from natural language processing to molecular graphs. Unlike standard message-passing networks, self-attention operates globally, computing pairwise interaction scores between all pairs of atoms in a single layer. A prominent development in this family is the Molecule Attention Transformer (MAT) proposed by Maziarka et al. [8]. MAT augments the dense self-attention mechanism by explicitly injecting two structural priors: a normalized 2D adjacency matrix representing covalent bond topology, and a spatial distance matrix derived from calculated 3D molecular conformations. By combining learned attention, topological connectivity, and 3D geometry into a convex linear combination, MAT aimed to incorporate the physical reality of molecules into a transformer architecture.
</p>
<p>
Despite the theoretical appeal of MAT, several critical questions remain unanswered in the published literature. First, MAT was presented alongside a large-scale self-supervised pretraining scheme involving two million molecules from ZINC and ChEMBL. It is unclear how much of its downstream accuracy stems from the attention architecture itself versus the pretraining dataset. Second, molecular machine learning models are often evaluated on randomly partitioned data, which can produce overly optimistic performance estimates because molecules with identical core scaffolds appear in both training and test splits [1, 9]. Third, the marginal predictive benefit of computing 3D Euclidean distances compared to standard 2D graph topology has not been isolated through systematic ablations. Finally, the relative utility of classical fingerprints versus learned transformers on small-scale biological datasets remains insufficiently explored under identical, paired cross-validation protocols.
</p>
<p>
This literature review and statistical evaluation investigates these questions. We examine the theoretical foundations of molecular machine learning across classical QSAR, graph convolutions, and attention mechanisms. We then introduce Group 14's controlled benchmark of MAT, baseline models, controlled ablations, an ECFP+MAT late-fusion hybrid, and pretrained checkpoints across seven tasks under both random and Bemis-Murcko scaffold splits. Through 2,940 completed training runs, paired hypothesis testing, and quantitative attention analysis, this review provides a balanced assessment of when and why structural inductive biases matter in molecular property prediction.
</p>

<div class="figure-span">
  <img src="figures/molecular_ml_evolution.png" alt="Evolution of Molecular Machine Learning Representations">
  <div class="caption">
    <b>Figure 1. Evolution of Molecular Machine Learning Representations.</b> (A) Classical physicochemical scalar descriptors (Hansch, Lipinski). (B) Circular topological fingerprints (ECFP4) hashing atom-centered circular radial neighborhoods into fixed 2,048-bit bit vectors. (C) Graph Neural Networks (GCN/MPNN) performing 1-hop localized message passing over covalent bonds. (D) Molecule Attention Transformer (MAT) performing dense $O(1)$ pairwise attention dynamically regularized by topological connectivity and 3D spatial geometry.
  </div>
</div>

<h1>2. Problem Statement &amp; Research Questions</h1>
<p class="no-indent">
Evaluating machine learning models for molecular property prediction is complicated by chemical distribution shifts, data scarcity, and architectural confounding. Most chemical property databases contain between a few hundred and a few thousand molecules. Within this small-data regime, deep architectures with millions of parameters risk severe overfitting, while classical tree-based models on rigid fingerprints often exhibit stronger sample efficiency [2].
</p>
<p>
Furthermore, reporting standards across the literature vary considerably. Many studies report performance on standard random train/test splits. In medicinal chemistry, however, real-world deployment requires models to predict properties for candidate molecules designed around novel chemical scaffolds. Random splits inadvertently leak structural fragments into test partitions, obscuring the true generalization error. Evaluating models on out-of-distribution Bemis-Murcko scaffold splits [9] provides a more honest assessment of practical utility.
</p>
<p>
Finally, while adding 3D conformational coordinates is conceptually appealing, generating 3D conformers computationally via distance geometry algorithms introduces conformer uncertainty and runtime overhead [10]. If the downstream predictive model does not extract measurable signal from pairwise spatial distances beyond what 2D topology already provides, the computational cost of conformer generation is unjustified.
</p>
<p>
To address these empirical and methodological challenges, this study organizes its literature analysis and benchmark evaluation around five explicit research questions:
</p>
<p>
<b>RQ1 (Architecture vs. Pretraining):</b> Does the predictive performance of MAT stem primarily from its geometry-aware attention architecture, or is it largely an artifact of large-scale self-supervised pretraining?
</p>
<p>
<b>RQ2 (Random vs. Scaffold Generalization):</b> How severely does predictive accuracy degrade when moving from random i.i.d. splits to out-of-distribution Bemis-Murcko scaffold splits, and do geometry-aware models exhibit smaller generalization gaps?
</p>
<p>
<b>RQ3 (Marginal Value of 3D Geometry):</b> Does explicitly providing calculated 3D inter-atomic distance matrices provide a statistically significant performance gain over 2D graph adjacency and learned self-attention alone?
</p>
<p>
<b>RQ4 (Classical vs. Learned Representations in Small-Data Regimes):</b> Under identical cross-validation partitions and tuning protocols, how do classical fingerprint models (Random Forest, Tanimoto-SVM) compare with learned GCN and MAT representations?
</p>
<p>
<b>RQ5 (Complementarity of Hybrid Representations):</b> Can a late-fusion hybrid combining fixed circular fingerprints (ECFP4) with learned MAT representations combine the domain robustness of classical QSAR with the flexibility of self-attention?
</p>

<h1>3. Review of Methodology</h1>
<h2>3.1 Classical QSAR and Fingerprint Methods</h2>
<p class="no-indent">
Classical Quantitative Structure-Activity Relationship (QSAR) methods translate chemical structures into static numerical vectors that describe molecular composition, electrostatics, and topology. The dominant representation in this class is the Extended-Connectivity Fingerprint (ECFP), formalized by Rogers and Hahn [3]. ECFP fingerprints are circular topological representations derived from a variant of the Morgan algorithm.
</p>
<p>
For a molecule with atom set $V$, an initial integer identifier is assigned to each atom $v \in V$ based on basic atomic invariants, including atomic number, number of heavy neighbors, formal charge, number of attached hydrogens, and ring flags. The algorithm then iterates through $R$ circular neighborhood expansions. At radius $r$, the representation of atom $v$ is updated by hashing its current identifier together with the identifiers and bond types of its immediate neighbors:
</p>
<div class="equation">
$$\text{ID}^{(r)}_v = \text{Hash}\left( \text{ID}^{(r-1)}_v, \; \left\{ (\text{bond}_{vw}, \text{ID}^{(r-1)}_w) \mid w \in \mathcal{N}(v) \right\} \right)$$
</div>
<p class="no-indent">
The resulting integer identifiers across all iterations and atoms are folded into a fixed-length bit vector using modulo hashing. ECFP4 denotes an expansion radius of $R=2$ (traversing paths of up to 4 bonds across), typically folded into 2,048 bits.
</p>
<p>
In predictive modeling, ECFP vectors are commonly paired with Random Forest (RF) [2]. Random Forest builds an ensemble of decorrelated decision trees, each trained on a bootstrap sample of the training instances, with split candidates chosen from a random subset of features. For molecular classification and regression, RF handles sparse high-dimensional bit vectors effectively without requiring feature normalization.
</p>
<p>
Alternatively, Support Vector Machines (SVM) can be adapted to molecular fingerprints using similarity kernels. Instead of standard radial basis functions, molecular QSAR frequently employs the Tanimoto (Jaccard) kernel [4], which measures the overlap of active bits between two binary fingerprint vectors $u, v \in \{0, 1\}^d$:
</p>
<div class="equation">
$$K_{\text{Tanimoto}}(u, v) = \frac{\sum_{i=1}^d \min(u_i, v_i)}{\sum_{i=1}^d \max(u_i, v_i)} = \frac{u \cdot v}{\|u\|_1 + \|v\|_1 - u \cdot v}$$
</div>
<p class="no-indent">
The Tanimoto kernel is a positive semi-definite Mercer kernel on binary vectors, providing a natural distance metric in chemical space that reflects shared substructural fragments.
</p>

<h2>3.2 Molecular Graph Representation</h2>
<p class="no-indent">
While circular fingerprints record the presence of specific subgraphs, they lose structural context due to bit collisions and cannot be updated via gradient descent. To enable end-to-end representation learning, molecules are formulated as attributed graphs $G = (V, E)$, where $V = \{v_1, \dots, v_n\}$ represents the set of $n$ atoms and $E = \{e_{ij}\}$ represents covalent chemical bonds.
</p>
<p>
Each atom $v_i$ is described by a feature vector $x_i \in \mathbb{R}^{d_{\text{atom}}}$ encoding local chemical properties: one-hot atomic species (e.g., C, N, O, S, halogens), atom degree, total hydrogen count, formal charge, ring membership, and aromaticity. Bond connectivity is captured by the adjacency matrix $A \in \{0, 1\}^{n \times n}$, where $A_{ij} = 1$ if a covalent bond connects atom $i$ and atom $j$, and $A_{ij} = 0$ otherwise. Self-loops are added to the adjacency matrix ($A + I$) to retain self-features during graph convolutions.
</p>

<h2>3.3 Graph Neural Networks</h2>
<p class="no-indent">
Graph Neural Networks learn continuous representations of molecular graphs through iterative neighborhood aggregation. In the general Message Passing Neural Network (MPNN) framework defined by Gilmer et al. [6], message functions $M_t$ and node update functions $U_t$ operate across discrete time steps $t = 1, \dots, T$:
</p>
<div class="equation">
$$m_v^{(t+1)} = \sum_{w \in \mathcal{N}(v)} M_t\left(h_v^{(t)}, h_w^{(t)}, e_{vw}\right), \quad h_v^{(t+1)} = U_t\left(h_v^{(t)}, m_v^{(t+1)}\right)$$
</div>
<p class="no-indent">
A foundational and computationally efficient specialization of this framework is the Graph Convolutional Network (GCN) of Kipf and Welling [5], which applies a first-order localized spectral approximation:
</p>
<div class="equation">
$$H^{(l+1)} = \sigma\left(\tilde{D}^{-\frac{1}{2}}\tilde{A}\tilde{D}^{-\frac{1}{2}}H^{(l)}W^{(l)}\right)$$
</div>
<p class="no-indent">
where $\tilde{A} = A + I_n$ is the adjacency matrix with added self-loops, $\tilde{D}_{ii} = \sum_j \tilde{A}_{ij}$ is its diagonal degree matrix, $W^{(l)}$ is a trainable weight matrix, and $\sigma(\cdot)$ is an activation function such as ReLU.
</p>
<p>
To map node-level representations $H^{(L)} \in \mathbb{R}^{n \times d_{\text{hidden}}}$ to a fixed-size molecular embedding $g \in \mathbb{R}^{d_{\text{mol}}}$, graph-level readout functions must satisfy permutation invariance. Standard choices include global mean pooling and global max pooling. Concatenating both pooling mechanisms preserves both the average atomic background and dominant functional landmarks:
</p>
<div class="equation">
$$g = \left[ \frac{1}{n}\sum_{i=1}^n h_i^{(L)} \; \Bigg\| \; \max_{i=1,\dots,n} h_i^{(L)} \right]$$
</div>

<h2>3.4 Self-Attention and Transformers</h2>
<p class="no-indent">
Although GNNs respect molecular topology, standard message-passing mechanisms suffer from receptive field bottlenecks and over-smoothing. The Transformer architecture introduced by Vaswani et al. [7] eliminates recurrent and localized message passing in favor of scaled dot-product multi-head self-attention. For an input sequence of atom vectors $H \in \mathbb{R}^{n \times d_{\text{model}}}$, linear projections produce query ($Q$), key ($K$), and value ($V$) representations:
</p>
<div class="equation">
$$Q = H W_Q, \quad K = H W_K, \quad V = H W_V$$
</div>
<p class="no-indent">
Self-attention scores are computed across all pairs of atoms simultaneously:
</p>
<div class="equation">
$$P_{\text{attn}} = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) \in \mathbb{R}^{n \times n}$$
</div>
<p class="no-indent">
The output representation is obtained by multiplying the attention weights by the value matrix: $\text{Attention}(Q, K, V) = P_{\text{attn}} V$. Because self-attention evaluates all atom pairs directly, the interaction path length between any two atoms is $O(1)$, resolving the localized diameter constraint of standard GNNs.
</p>

<div class="figure-span">
  <img src="figures/mat_architecture.png" alt="MAT Architecture and Heatmaps">
  <div class="caption">
    <b>Figure 2. Molecule Attention Transformer Architecture and Empirical Attention Fusion.</b> (A) The input molecular graph and 3D conformer coordinates generate three explicit $N \times N$ matrices: learned dot-product attention $P_{\text{attn}}$, 3D Euclidean distance decay $g(D)$, and normalized covalent adjacency $A_{\text{norm}}$. (B) Real $13 \times 13$ interaction heatmaps computed for Aspirin demonstrate how spatial distance and graph topology regularize dense attention into $P_{\text{weighted}}$. (C) The encoder layer integrates LayerNorm, residual additions, position-wise feed-forward layers, and masked mean pooling.
  </div>
</div>

<h2>3.5 The Molecule Attention Transformer (MAT)</h2>
<p class="no-indent">
Pure self-attention operates as a fully connected graph, treating all pairs of tokens symmetrically unless explicit structural inductive biases are supplied. To address this challenge, Maziarka et al. [8] developed the Molecule Attention Transformer (MAT). MAT explicitly modifies the attention matrix in each transformer layer by combining learned self-attention with two fixed, domain-specific physical matrices: a 2D topological graph matrix and a 3D inter-atomic distance matrix.
</p>
<p>
For each head in an encoder layer, the fused attention weight matrix $P_{\text{weighted}} \in \mathbb{R}^{n \times n}$ is defined as a convex linear combination:
</p>
<div class="equation">
$$P_{\text{weighted}} = \lambda_a \cdot P_{\text{attn}} + \lambda_d \cdot g(D) + \lambda_g \cdot A_{\text{norm}}$$
</div>
<p class="no-indent">
subject to parameter constraints $\lambda_a + \lambda_d + \lambda_g = 1$, with $\lambda_a, \lambda_d, \lambda_g \ge 0$. Here, $g(D)$ applies an exponential decay kernel $g(D)_{ij} = \exp(-D_{ij})$ over 3D Euclidean distances $D_{ij} = \|p_i - p_j\|_2$, and $A_{\text{norm}} = D_A^{-1}(A + I_n)$ provides row-normalized covalent connectivity.
</p>

<h2>3.6 Three-Dimensional Representations</h2>
<p class="no-indent">
A critical theoretical distinction must be drawn between distance-augmented attention (as in MAT) and modern SE(3)/E(3)-equivariant geometric neural networks. True geometric architectures, such as SchNet [11] and E(n)-Equivariant Graph Neural Networks (EGNN) [12], update both scalar atom features and 3D spatial coordinate vectors throughout message passing, guaranteeing exact mathematical equivariance to translations, rotations, and reflections in 3D Euclidean space.
</p>
<p>
In contrast, MAT uses 3D geometry solely as an invariant static pairwise scalar distance matrix $D_{ij} = \|p_i - p_j\|_2$. Furthermore, in high-throughput virtual screening, experimentally verified 3D crystal structures are rarely available for newly designed screening libraries. Models must rely on computationally generated 3D conformers (e.g. via RDKit ETKDGv3 [10] with UFF relaxation), which introduces conformational noise if the calculated static structure does not match the solution-state ensemble.
</p>

<h2>3.7 Molecular Pretraining and Transfer Learning</h2>
<p class="no-indent">
Because labelled datasets for specific clinical or toxicological endpoints are often small ($N &lt; 2,500$), deep models risk overfitting. To mitigate data scarcity, recent literature has explored self-supervised pretraining on large databases of unlabelled molecules, such as ZINC or ChEMBL [8, 13]. Self-supervised pretraining objectives typically mask a subset of atomic features or graph fragments and train the network to reconstruct the missing information. However, pretraining introduces a confounding factor into architectural benchmarking: isolating whether gains stem from the architecture or representation transfer requires controlled fine-tuning comparisons against scratch baselines.
</p>

<h1>4. Critical Comparison of Existing Literature</h1>
<p class="no-indent">
Table 1 synthesizes the four primary paradigms in molecular machine learning. Classical QSAR models possess strong domain-specific inductive biases suited to small sample regimes ($N \le 2,000$). GNNs enforce topological invariants, while MAT balances global dense attention with explicit physical matrices.
</p>

<div class="table-span">
  <div style="font-weight:bold; font-size:8.5pt; margin-bottom:2px;">Table 1. Systematic comparison of molecular machine learning paradigms across representation types, physical inductive biases, computational complexity, and sample efficiency.</div>
  <table>
    <thead>
      <tr>
        <th style="text-align:left;">Dimension</th>
        <th>Classical QSAR</th>
        <th>Graph Neural Networks</th>
        <th>Molecule Attention Transformer</th>
        <th>Equivariant Geometric Networks</th>
      </tr>
    </thead>
    <tbody>
      <tr>
        <td style="text-align:left; font-weight:600;">Primary Input</td>
        <td>ECFP4 Fingerprints</td>
        <td>2D Molecular Graph</td>
        <td>Graph + Distance Matrix</td>
        <td>3D Atomic Coordinates</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Input Symmetries</td>
        <td>Invariant by construction</td>
        <td>Invariant to atom indexing</td>
        <td>Invariant to atom indexing</td>
        <td>E(3) / SE(3) Equivariant</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Learned Representation</td>
        <td>No (Fixed bit vector)</td>
        <td>Yes (Node/Graph embeddings)</td>
        <td>Yes (Dense Transformer states)</td>
        <td>Yes (Continuous spatial fields)</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Explicit Topology</td>
        <td>Indirect (Circular radii)</td>
        <td>Direct (Adjacency matrix)</td>
        <td>Direct (Normalized adjacency)</td>
        <td>Implicit / Distance cutoffs</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Spatial Geometry</td>
        <td>None</td>
        <td>None</td>
        <td>Direct ($N \times N$ Euclidean distance)</td>
        <td>Direct (Coordinate updates)</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Data Efficiency</td>
        <td>High ($N &lt; 1,000$)</td>
        <td>Moderate</td>
        <td>Moderate / Low</td>
        <td>Low (Typically $N &gt; 10^4$)</td>
      </tr>
      <tr>
        <td style="text-align:left; font-weight:600;">Interpretability</td>
        <td>Substructure bits</td>
        <td>Node/edge attribution</td>
        <td>Multi-head attention weights</td>
        <td>Spatial force decomposition</td>
      </tr>
      <tr class="bottom-rule">
        <td style="text-align:left; font-weight:600;">Compute Requirements</td>
        <td>Low (Seconds on CPU)</td>
        <td>Moderate (Minutes on CPU/GPU)</td>
        <td>High (Quadratic in atoms)</td>
        <td>High (Continuous convolution)</td>
      </tr>
    </tbody>
  </table>
</div>

<h1>5. Limitations and Gaps in Existing Literature</h1>
<p class="no-indent">
A rigorous synthesis of published molecular property prediction literature reveals several recurring limitations:
</p>
<p>
<b>Gap 1 (Confounding Architecture with Pretraining):</b> Most studies reporting strong transformer results evaluate models that were fine-tuned from large pretrained checkpoints. Relatively few studies provide carefully tuned, fully converged scratch baselines using the identical architecture.
</p>
<p>
<b>Gap 2 (Optimistic Random Split Bias):</b> While MoleculeNet [1] defined Bemis-Murcko scaffold splitting, many downstream benchmarking papers continue to emphasize random cross-validation. Evaluating models primarily on random splits leaves their true generalization under chemical scaffold shifts uncharacterized.
</p>
<p>
<b>Gap 3 (Unverified Contribution of 3D Geometry):</b> Although MAT introduces both 2D graph adjacency and 3D Euclidean distances into attention, the original study did not report single-term ablation experiments (i.e. setting $\lambda_d = 0$ while holding all other terms constant).
</p>
<p>
<b>Gap 4 (Neglect of the Small-Data Regime):</b> Real-world drug optimization programs routinely operate with fewer than 2,000 measured compounds. Head-to-head comparisons of transformers against properly tuned classical models in this low-data regime remain sparse.
</p>
<p>
<b>Gap 5 (Under-Exploration of Hybrid Representations):</b> Circular fingerprints and learned graph representations are typically treated as mutually exclusive alternatives. Relatively few studies investigate whether combining static topological fingerprints with learned transformer representations via late fusion can yield complementary advantages.
</p>
<p>
<b>Gap 6 (Lack of Paired Statistical Testing):</b> Standard practice in molecular machine learning relies on reporting mean test metrics across 3 or 5 splits without paired hypothesis testing or family-wise error rate corrections.
</p>
<p>
<b>Gap 7 (Opacity of Attention Mechanisms):</b> Attention maps are often presented as qualitative heatmaps for individual molecules, without systematic, corpus-wide quantification of whether learned attention weights correlate with physical distance, covalent bonds, or specific atom classes.
</p>

<h1>6. Proposed and Implemented Benchmark Framework</h1>
<h2>6.1 Benchmark Tasks and Physical Scale Recovery</h2>
<p class="no-indent">
The evaluation incorporates seven benchmark datasets released with the original MAT paper [8]: BBBP (blood-brain barrier), ESOL (solubility), FreeSolv (hydration energy), Estrogen Receptor-$\alpha$, Estrogen Receptor-$\beta$, MetStab-high, and MetStab-low.
</p>
<p>
In the official MAT repository, regression targets for ESOL and FreeSolv were distributed as z-scored values. Group 14 matched every molecule to Delaney's original dataset and the Mobley Lab FreeSolv database, recovering the exact physical scaling factors with residuals $&lt; 10^{-14}$:
</p>
<div class="equation">
$$y_{\text{ESOL}} = 2.0955 \cdot z - 3.0501 \quad [\log_{10}(\text{mol/L})]$$
$$y_{\text{FreeSolv}} = 3.8448 \cdot z - 3.8030 \quad [\text{kcal/mol}]$$
</div>

<h2>6.2 Data Curation and The Acyclic Scaffold Fix</h2>
<p class="no-indent">
Molecules were parsed, salt-stripped to the largest organic fragment, canonicalized, deduplicated, and filtered at 100 heavy atoms. 3D conformations were generated using RDKit ETKDGv3 [10] with UFF relaxation (8,407 embedded in 3D; 14 used 2D fallback).
</p>
<p>
A subtle flaw was identified in standard scaffold split implementations: ring-free molecules possess an empty scaffold string (<code>""</code>). Naive implementations lump all acyclic compounds into a single fold, severely skewing fold balance (e.g. half of FreeSolv). Group 14 resolved this by treating each acyclic molecule as its own unique group (<code>"acyclic:{i}"</code>) and applying greedy size-balanced allocation, ensuring fold balance and scaffold disjointness.
</p>

<h2>6.3 Evaluated Models and Invariant Ablations</h2>
<p class="no-indent">
Tier 1 evaluated 8 models across 5 seeds $\times$ 5 folds (25 paired partitions per task/split): Random Forest on ECFP4, Tanimoto-SVM on ECFP4, GCN, scratch MAT, three invariant ablations (MAT-NoGraph: $\lambda_g=0$, MAT-NoDistance: $\lambda_d=0$, MAT-NoAttention: $\lambda_a=0$), and an ECFP+MAT late-fusion hybrid. Tier 2 evaluated the 42M-parameter pretrained model against an identical architecture trained from scratch across 140 GPU runs.
</p>

<div class="figure-span">
  <img src="figures/experimental_pipeline.png" alt="Empirical Results Across 2,940 Evaluated Models">
  <div class="caption">
    <b>Figure 3. Empirical Results Across 2,940 Evaluated Models.</b> (A) Ablation forest plot showing the marginal predictive contribution of each MAT term ($\Delta = \text{Score}_{\text{MAT}} - \text{Score}_{\text{Ablation}}$) across classification tasks with 95% confidence intervals. Self-attention provides substantial gain ($p &lt; 0.001$), graph topology adds consistent modest benefit ($p &lt; 0.05$), while 3D distance hovers at zero. (B) Generalization drop under scaffold shift ($\Delta \text{ROC-AUC} = \text{Random} - \text{Scaffold}$) demonstrates that all models suffer under out-of-distribution frameworks, with MAT degrading slightly less than classical baselines.
  </div>
</div>

<h1>7. Experimental Insights</h1>
<p class="no-indent">
Across Tier 1 (2,800 runs) and Tier 2 (140 runs), 2,940 models were evaluated without failure. Table 2 summarizes primary performance metrics over 25 paired cross-validation folds. Differences were tested using two-sided Wilcoxon signed-rank tests with Holm-Bonferroni multiplicity corrections and paired $t$-tests.
</p>

<div class="table-span">
  <div style="font-weight:bold; font-size:8.5pt; margin-bottom:2px;">Table 2. Tier 1 benchmark results across seven MoleculeNet tasks (Mean $\pm$ 95% CI over 25 paired folds). Classification reported in ROC-AUC ($\uparrow$); regression in recovered physical units ($\downarrow$: ESOL in $\log_{10}\text{mol/L}$, FreeSolv in $\text{kcal/mol}$). Bold indicates the top-performing model per split.</div>
  <table>
    <thead>
      <tr>
        <th style="text-align:left;">Model Architecture</th>
        <th>BBBP (ROC-AUC)</th>
        <th>ESOL (RMSE)</th>
        <th>FreeSolv (RMSE)</th>
        <th>Estrogen-$\alpha$ (ROC-AUC)</th>
        <th>MetStab-high (ROC-AUC)</th>
      </tr>
    </thead>
    <tbody>
      <tr class="subhead"><td colspan="6">Random 5-Fold Partition (i.i.d.)</td></tr>
      <tr>
        <td style="text-align:left;">RF (ECFP4)</td>
        <td>$0.921 \pm 0.007$</td>
        <td>$1.203 \pm 0.031$</td>
        <td>$2.262 \pm 0.124$</td>
        <td>$0.968 \pm 0.003$</td>
        <td>$\mathbf{0.902 \pm 0.008}$</td>
      </tr>
      <tr>
        <td style="text-align:left;">SVM/SVR (Tanimoto)</td>
        <td>$\mathbf{0.921 \pm 0.006}$</td>
        <td>$1.017 \pm 0.029$</td>
        <td>$1.812 \pm 0.114$</td>
        <td>$\mathbf{0.969 \pm 0.003}$</td>
        <td>$\mathbf{0.904 \pm 0.009}$</td>
      </tr>
      <tr>
        <td style="text-align:left;">GCN</td>
        <td>$0.899 \pm 0.011$</td>
        <td>$0.958 \pm 0.035$</td>
        <td>$\mathbf{1.301 \pm 0.070}$</td>
        <td>$0.956 \pm 0.003$</td>
        <td>$0.848 \pm 0.016$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT (Scratch)</td>
        <td>$0.892 \pm 0.014$</td>
        <td>$\mathbf{0.808 \pm 0.033}$</td>
        <td>$1.417 \pm 0.081$</td>
        <td>$0.953 \pm 0.003$</td>
        <td>$0.791 \pm 0.025$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoGraph</td>
        <td>$0.883 \pm 0.015$</td>
        <td>$0.861 \pm 0.069$</td>
        <td>$1.445 \pm 0.100$</td>
        <td>$0.947 \pm 0.004$</td>
        <td>$0.778 \pm 0.022$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoDistance</td>
        <td>$0.887 \pm 0.016$</td>
        <td>$0.819 \pm 0.036$</td>
        <td>$1.461 \pm 0.101$</td>
        <td>$0.952 \pm 0.004$</td>
        <td>$0.789 \pm 0.020$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoAttention</td>
        <td>$0.855 \pm 0.013$</td>
        <td>$0.949 \pm 0.042$</td>
        <td>$1.760 \pm 0.089$</td>
        <td>$0.925 \pm 0.004$</td>
        <td>$0.734 \pm 0.030$</td>
      </tr>
      <tr>
        <td style="text-align:left;">ECFP+MAT Hybrid</td>
        <td>$0.911 \pm 0.007$</td>
        <td>$1.029 \pm 0.036$</td>
        <td>$1.456 \pm 0.066$</td>
        <td>$\mathbf{0.969 \pm 0.003}$</td>
        <td>$0.898 \pm 0.008$</td>
      </tr>
      <tr class="subhead"><td colspan="6">Bemis-Murcko Scaffold 5-Fold Partition (Out-of-Distribution)</td></tr>
      <tr>
        <td style="text-align:left;">RF (ECFP4)</td>
        <td>$0.902 \pm 0.010$</td>
        <td>$1.619 \pm 0.149$</td>
        <td>$2.491 \pm 0.239$</td>
        <td>$0.952 \pm 0.007$</td>
        <td>$\mathbf{0.870 \pm 0.013}$</td>
      </tr>
      <tr>
        <td style="text-align:left;">SVM/SVR (Tanimoto)</td>
        <td>$\mathbf{0.904 \pm 0.012}$</td>
        <td>$1.323 \pm 0.084$</td>
        <td>$2.217 \pm 0.213$</td>
        <td>$\mathbf{0.954 \pm 0.006}$</td>
        <td>$0.861 \pm 0.010$</td>
      </tr>
      <tr>
        <td style="text-align:left;">GCN</td>
        <td>$0.859 \pm 0.017$</td>
        <td>$1.069 \pm 0.036$</td>
        <td>$\mathbf{1.639 \pm 0.160}$</td>
        <td>$0.949 \pm 0.006$</td>
        <td>$0.774 \pm 0.025$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT (Scratch)</td>
        <td>$0.876 \pm 0.014$</td>
        <td>$\mathbf{1.047 \pm 0.090}$</td>
        <td>$1.659 \pm 0.120$</td>
        <td>$0.937 \pm 0.008$</td>
        <td>$0.751 \pm 0.027$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoGraph</td>
        <td>$0.875 \pm 0.014$</td>
        <td>$1.098 \pm 0.116$</td>
        <td>$1.713 \pm 0.137$</td>
        <td>$0.929 \pm 0.008$</td>
        <td>$0.736 \pm 0.027$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoDistance</td>
        <td>$0.873 \pm 0.017$</td>
        <td>$1.033 \pm 0.047$</td>
        <td>$1.631 \pm 0.121$</td>
        <td>$0.932 \pm 0.008$</td>
        <td>$0.752 \pm 0.025$</td>
      </tr>
      <tr>
        <td style="text-align:left;">MAT-NoAttention</td>
        <td>$0.850 \pm 0.018$</td>
        <td>$1.069 \pm 0.057$</td>
        <td>$1.833 \pm 0.177$</td>
        <td>$0.912 \pm 0.008$</td>
        <td>$0.696 \pm 0.032$</td>
      </tr>
      <tr class="bottom-rule">
        <td style="text-align:left;">ECFP+MAT Hybrid</td>
        <td>$0.888 \pm 0.013$</td>
        <td>$1.235 \pm 0.071$</td>
        <td>$1.682 \pm 0.158$</td>
        <td>$0.948 \pm 0.007$</td>
        <td>$0.851 \pm 0.017$</td>
      </tr>
    </tbody>
  </table>
</div>

<div class="figure-span">
  <img src="figures/scaffold_split.png" alt="Bemis-Murcko Scaffold Partitioning and The Acyclic Grouping Fix">
  <div class="caption">
    <b>Figure 4. Bemis-Murcko Scaffold Partitioning and The Acyclic Grouping Fix.</b> (A) Extraction of core molecular frameworks (rings and linkers in solid blue) from representative drug structures, stripping variable alkyl and halide side chains. (B) Contrast between random splitting (scaffold leakage) and scaffold splitting (zero scaffold overlap). (C) Resolution of the acyclic grouping defect, assigning ring-free molecules unique identifiers (<code>"acyclic:{i}"</code>) to prevent fold collapse.
  </div>
</div>

<h2>7.1 Finding 1: Classical QSAR Dominates Bioactivity Classification</h2>
<p class="no-indent">
Across all five classification endpoints (BBBP, Estrogen-$\alpha$, Estrogen-$\beta$, MetStab-high, MetStab-low), the classical fingerprint baselines (RF and Tanimoto-SVM) consistently achieved the highest ROC-AUC under both split regimes. For example, on MetStab-high under random splitting, Tanimoto-SVM scored $0.904 \pm 0.009$, compared to $0.791 \pm 0.025$ for MAT trained from scratch. In paired Wilcoxon signed-rank tests, classical models significantly outperformed scratch MAT on 5 out of 7 tasks under both random and scaffold splits ($p &lt; 0.001$).
</p>

<h2>7.2 Finding 2: Graph and Attention Models Excel at Regression</h2>
<p class="no-indent">
Conversely, on the two thermodynamic regression tasks (ESOL aqueous solubility and FreeSolv hydration energy), MAT and GCN substantially outperformed the classical models. On random splits, MAT achieved an ESOL RMSE of $0.808 \log_{10}\text{mol/L}$ compared to $1.203 \log_{10}\text{mol/L}$ for Random Forest—a 33% reduction in error. On FreeSolv, GCN ($1.301\text{ kcal/mol}$) and MAT ($1.417\text{ kcal/mol}$) performed significantly better than Random Forest ($2.262\text{ kcal/mol}$).
</p>

<h2>7.3 Finding 3: Systematic Ablation Analysis</h2>
<p class="no-indent">
The controlled ablation experiments provide clear answers regarding MAT's attention components (Figure 3A):
</p>
<p>
<b>Learned Self-Attention ($\lambda_a$):</b> Removing self-attention (MAT-NoAttention) severely degraded performance across all tasks, resulting in statistically significant losses on 7/7 random tasks and 5/7 scaffold tasks ($p &lt; 0.001$). Performance dropped by up to $0.12$ ROC-AUC.
</p>
<p>
<b>Graph Topology ($\lambda_g$):</b> Removing the 2D normalized adjacency matrix (MAT-NoGraph) caused small but consistent performance drops across classification tasks, with statistically significant reductions on 5/7 random tasks ($p &lt; 0.05$) and 3/7 scaffold tasks.
</p>
<p>
<b>3D Euclidean Distances ($\lambda_d$):</b> Removing the 3D distance component (MAT-NoDistance) produced <b>no statistically significant change in performance across any of the seven tasks under either split regime</b> (all $|\Delta| \le 0.011, p &gt; 0.05$). Under scaffold splitting on ESOL and FreeSolv, point estimates for MAT-NoDistance were slightly better than full MAT.
</p>

<h2>7.4 Finding 4: Generalization Gap Under Scaffold Shift</h2>
<p class="no-indent">
Evaluating models on Bemis-Murcko scaffold splits produced noticeable performance drops across all model families (Figure 3B). The mean ROC-AUC drop on the five classification tasks was:
MAT-NoDistance (0.025) $&lt;$ MAT-NoGraph (0.026) $\le$ MAT (0.027) $&lt;$ RF (0.032) $\approx$ SVM (0.033) $&lt;$ GCN (0.043).
Although MAT displayed a smaller average generalization gap than the fingerprint models, classical models maintained higher absolute ROC-AUC scores on all classification endpoints under scaffold splits.
</p>

<h2>7.5 Finding 5: Hybrid Bridges the Performance Gap</h2>
<p class="no-indent">
The ECFP+MAT late-fusion hybrid achieved the most balanced overall profile. On classification tasks, the hybrid closed most of the gap between MAT and Random Forest (e.g. reaching $0.898$ on MetStab-high random, closely matching RF's $0.902$). On regression tasks, it preserved most of MAT's accuracy, outperforming RF on both ESOL and FreeSolv.
</p>

<h2>7.6 Finding 6: Pretrained MAT Accelerates Imbalanced Learning</h2>
<p class="no-indent">
In Tier 2 experiments (42M-parameter model, 5 seeds on Fold 0), pretraining yielded higher point estimates on 7/7 random tasks and 6/7 scaffold tasks relative to an identical architecture trained from scratch. The largest improvements occurred on the small, imbalanced MetStab endpoints (+0.05 to +0.07 ROC-AUC, $p &lt; 0.05$). However, under the 15-epoch fine-tuning budget, the 42M-parameter model did not outperform a compact scratch MAT model trained to full convergence.
</p>

<h2>7.7 Finding 7: Learned Attention Heads Are Delocalized</h2>
<p class="no-indent">
Systematic tracking of MAT's attention distributions revealed that learned self-attention ($P_{\text{attn}}$) does not naturally focus on local bonded environments. The proportion of attention mass sent to covalently bonded neighbors was between $0.072$ and $0.119$, which is <i>below</i> a random uniform baseline ($0.090$ to $0.170$). The Spearman rank correlation between learned attention weights and inverse 3D distance was near zero or slightly negative ($\rho \approx -0.03$ to $-0.07$). Physical locality in MAT is not learned by the transformer; it is imposed directly by the fixed structural priors $A_{\text{norm}}$ and $g(D)$. The learned attention heads instead prioritize global structural features, allocating up to 32.5% of their mass to the dummy readout node and attending to heteroatoms at 2 to 4 times the rate of aromatic carbons.
</p>

<h1>8. Discussion</h1>
<h2>8.1 Why Did 3D Distance Matrices Fail to Improve Performance?</h2>
<p class="no-indent">
The finding that MAT's 3D distance term $g(D)$ provided no statistically significant advantage challenges the intuitive assumption that adding spatial coordinates must improve molecular property prediction. Several factors explain this outcome:
</p>
<p>
<b>Conformational Ensembles vs. Static Conformers:</b> Drug-like small molecules in aqueous solution exist as dynamic conformational ensembles rather than single rigid structures. Calculating a single static conformer via ETKDG and UFF neglects thermal fluctuations and entropic contributions. The static distance matrix may introduce conformational artifacts that do not match the solution-state ensemble.
</p>
<p>
<b>Redundancy with 2D Graph Topology:</b> For the majority of small drug-like molecules, 3D inter-atomic distances are strongly constrained by 2D covalent bonding patterns and hybridization states. The normalized adjacency matrix $A_{\text{norm}}$ already provides the primary structural locality signal, making the additional distance matrix largely redundant.
</p>
<p>
<b>Simplicity of the Distance Kernel:</b> MAT maps Euclidean distances through an exponential decay function. Unlike equivariant graph networks that model continuous 3D directional vectors, MAT flattens spatial information into scalar interaction weights, limiting the expressiveness of the geometric prior.
</p>

<h2>8.2 Why Do Classical Fingerprints Remain Strong Baselines?</h2>
<p class="no-indent">
The continued strength of Random Forest and Tanimoto-SVM on bioactivity endpoints reflects the nature of biological target binding. Binding events often depend on specific local pharmacophore fragments (e.g. a hydrogen-bond donor positioned at a specific distance from an aromatic ring). Circular ECFP fingerprints represent these exact sub-structures explicitly. When training data is limited, decision trees can split directly on key pharmacophoric bits without needing to learn them from scratch.
</p>

<h1>9. Limitations</h1>
<p class="no-indent">
To maintain scientific integrity, several boundary conditions must be acknowledged:
(1) The evaluation was restricted to seven MoleculeNet tasks ($N \le 2,391$).
(2) Due to computational constraints during Tier 1 cross-validation, scratch MAT models used compact configurations ($d_{\text{model}} \in \{64, 128\}$, 2 to 4 layers).
(3) Conformers were generated using a single heuristic tool (RDKit ETKDGv3 + UFF).
(4) Tier 2 pretrained-vs-scratch comparisons operated under a 15-epoch fine-tuning budget.
(5) Fold scores within cross-validation share training instances; non-parametric Wilcoxon tests and seed-level aggregation were reported to provide conservative checks.
</p>

<h1>10. Conclusion</h1>
<p class="no-indent">
This literature review and statistical evaluation re-examined the foundations of molecular property prediction across classical QSAR, graph convolutions, and attention-based transformers. By evaluating the Molecule Attention Transformer (MAT) alongside tuned baselines, controlled ablations, and an ECFP+MAT hybrid across 2,940 paired runs on seven MoleculeNet tasks, several key insights emerge:
</p>
<p>
1. Learned self-attention provides the foundation of MAT's representation power, while 2D covalent adjacency contributes consistent, modest improvements.
</p>
<p>
2. In contrast to initial expectations, explicit 3D inter-atomic distances generated from static conformers provided no statistically significant predictive advantage on any evaluated task.
</p>
<p>
3. Classical QSAR models (Random Forest, Tanimoto-SVM on ECFP4) remain strong baselines for bioactivity classification in small-data regimes, while transformers excel at physical-chemistry regressions.
</p>
<p>
4. The ECFP+MAT late-fusion hybrid effectively combines the strengths of both representations, achieving near-classical classification performance while retaining transformer regression accuracy.
</p>
<p>
Future research should focus on true SE(3)-equivariant architectures that account for conformational ensembles, while adopting rigorous paired statistical testing and scaffold-based validation as standard practice in molecular machine learning.
</p>

<h1>References</h1>
<ol class="references">
  <li>Z. Wu, B. Ramsundar, E. N. Feinberg, et al. MoleculeNet: a benchmark for molecular machine learning. <i>Chemical Science</i>, 9(2):513–530, 2018.</li>
  <li>V. Svetnik, A. Liaw, C. Tong, et al. Random Forest: A classification and regression tool for quantitative structure–activity relationships. <i>J. Chem. Inf. Comput. Sci.</i>, 43(6):1947–1958, 2003.</li>
  <li>D. Rogers and M. Hahn. Extended-connectivity fingerprints. <i>Journal of Chemical Information and Modeling</i>, 50(5):742–754, 2010.</li>
  <li>L. Ralaivola, S. J. Swamidass, H. Saigo, and P. Baldi. Graph kernels for chemical structures. <i>Neural Networks</i>, 18(8):1093–1110, 2005.</li>
  <li>T. N. Kipf and M. Welling. Semi-supervised classification with graph convolutional networks. In <i>ICLR</i>, 2017.</li>
  <li>J. Gilmer, S. S. Schoenholz, P. F. Riley, et al. Neural message passing for quantum chemistry. In <i>ICML</i>, PMLR 70:1263–1272, 2017.</li>
  <li>A. Vaswani, N. Shazeer, N. Parmar, et al. Attention is all you need. In <i>NeurIPS</i>, volume 30, 2017.</li>
  <li>{\L}. Maziarka, T. Danel, S. Mucha, et al. Molecule Attention Transformer. <i>arXiv preprint arXiv:2002.08264</i>, 2020.</li>
  <li>G. W. Bemis and M. A. Murcko. The properties of known drugs. 1. Molecular frameworks. <i>Journal of Medicinal Chemistry</i>, 39(15):2887–2893, 1996.</li>
  <li>S. Riniker and G. A. Landrum. Better informed distance geometry: using conformation sampling to improve the RDKit distance geometry algorithm. <i>J. Chem. Inf. Model.</i>, 55(12):2562–2574, 2015.</li>
  <li>K. T. Sch{\"u}tt, H. E. Sauceda, P.-J. Kindermans, et al. SchNet–A deep learning architecture for molecules and materials. <i>The Journal of Chemical Physics</i>, 148(24):241722, 2018.</li>
  <li>V. G. Satorras, E. Hoogeboom, and M. Welling. E(n) equivariant graph neural networks. In <i>ICML</i>, PMLR 139:9323–9332, 2021.</li>
  <li>Y. Rong, Y. Bian, T. Xu, et al. Self-supervised graph transformer on large-scale molecular data. In <i>NeurIPS</i>, volume 33, pages 12559–12571, 2020.</li>
</ol>

</div>
</body>
</html>
"""

def main():
    print(f"Writing render HTML to {HTML_PATH}...")
    with open(HTML_PATH, "w", encoding="utf-8") as f:
        f.write(HTML_CONTENT)

    abs_html = os.path.abspath(HTML_PATH)
    abs_pdf = os.path.abspath(OUTPUT_PDF)
    file_url = f"file:///{abs_html.replace(os.sep, '/')}"

    print(f"Compiling PDF via headless Edge: {abs_pdf}...")
    cmd = [
        EDGE_PATH,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--run-all-compositor-stages-before-draw",
        f"--print-to-pdf={abs_pdf}",
        file_url
    ]

    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    time.sleep(2)

    if os.path.exists(abs_pdf) and os.path.getsize(abs_pdf) > 1000:
        size_kb = os.path.getsize(abs_pdf) / 1024
        print(f"SUCCESS: Generated {abs_pdf} ({size_kb:.1f} KB)")
    else:
        print(f"FAILED to generate PDF. Return code: {res.returncode}")
        print("Stderr:", res.stderr)

if __name__ == "__main__":
    main()
