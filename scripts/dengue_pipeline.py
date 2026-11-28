"""End-to-end fast parallel pipeline for Dengue Virus Type 2 (DENV-2) antiviral bioactivity prediction.

1. Curates ChEMBL CHEMBL613966 (DENV-2) IC50/EC50 data at the 10 uM (10,000 nM) potency threshold.
2. Cleans molecules (salt-strip, canonicalize, conflict removal, <=100 heavy atoms) via molbench.data.
3. Featurizes in parallel (28D atom features, adjacency, 3D ETKDGv3 conformer distances, 2048-bit ECFP4).
4. Builds Stratified Random & Balanced Bemis-Murcko Scaffold 5-fold CV splits (3 seeds = 15 folds/split).
5. Trains & benchmarks 5 compact models in parallel across CPU workers:
   - Compact ECFP+MAT Hybrid (~170k params, regularized for small datasets)
   - Compact MAT (d_model=64, N=2, h=4)
   - Compact GCN (hidden=64, n_layers=2)
   - Tanimoto-Kernel SVM
   - Random Forest (ECFP4)
6. Computes paired statistical tests (Wilcoxon & paired t-test), 95% CIs, and saves the best compact model.
"""
from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DENGUE_DIR = ROOT / "data" / "dengue"
OUT_DIR = ROOT / "results" / "dengue"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 123, 456]
N_FOLDS = 5
SPLITS = ["random", "scaffold"]

MODEL_CONFIGS = {
    "rf": dict(n_estimators=500, max_features="sqrt", min_samples_leaf=1, class_weight="balanced"),
    "svm": dict(C=1.0, class_weight="balanced"),
    "gcn": dict(hidden=64, n_layers=2, lr=1e-3, dropout=0.2, batch_size=32, weight_decay=1e-4),
    "mat": dict(d_model=64, N=2, h=4, lr=1e-3, dropout=0.2, batch_size=32,
                distance_matrix_kernel="softmax", weight_decay=1e-4),
    "hybrid": dict(d_model=64, N=2, h=4, d_fp=128, lr=1e-3, dropout=0.25, batch_size=32,
                   distance_matrix_kernel="softmax", weight_decay=1e-4),
}

_WORKER_DATA = None


def curate_dengue_data() -> tuple[pd.DataFrame, dict]:
    from molbench import data as D

    acts = []
    for fname in ["act_denv2.json", "act_denv2_p2.json"]:
        with open(DENGUE_DIR / fname, "r", encoding="utf-8") as f:
            acts.extend(json.load(f)["activities"])

    raw_rows = []
    for a in acts:
        smi = a.get("canonical_smiles")
        st = a.get("standard_type")
        rel = a.get("standard_relation")
        val = a.get("normalized_value_nM")
        if not smi or st not in ("EC50", "IC50") or val is None or val <= 0:
            continue
        if val <= 10000.0 and rel in ("=", "<", "<="):
            raw_rows.append((smi, 1.0))
        elif val > 10000.0 and rel in ("=", ">", ">="):
            raw_rows.append((smi, 0.0))

    raw_df = pd.DataFrame(raw_rows, columns=["smiles", "y"])
    clean_df, log = D.clean_dataset(raw_df, task_type="clf")
    clean_df.to_csv(DENGUE_DIR / "dengue_clean.csv", index=False)
    with open(DENGUE_DIR / "dengue_cleaning_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    return clean_df, log


def _featurize_fast(smiles: str) -> dict:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from molbench import config as C
    from molbench import featurize as Fz

    mol = Chem.MolFromSmiles(smiles)
    molh = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = C.CONFORMER_SEED
    params.maxIterations = 50
    if mol.GetNumHeavyAtoms() > 50:
        params.useRandomCoords = True
    cid = AllChem.EmbedMolecule(molh, params)
    if cid >= 0:
        try:
            AllChem.UFFOptimizeMolecule(molh, maxIters=50)
        except Exception:
            pass
        mol3d = Chem.RemoveHs(molh)
        method = "etkdg"
    else:
        mol3d = Chem.Mol(mol)
        AllChem.Compute2DCoords(mol3d)
        method = "2d"
    afm, adj, dist = Fz.featurize_mol(mol3d, add_dummy_node=True)
    return {
        "smiles": smiles,
        "afm": afm,
        "adj": adj,
        "dist": dist,
        "ecfp": Fz.ecfp(smiles),
        "conformer": method,
        "n_atoms": int(mol.GetNumAtoms()),
    }


def prepare_features_and_splits(df: pd.DataFrame, jobs: int = 12):
    from molbench import data as D

    cache_file = DENGUE_DIR / "dengue_cache.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            cache = pickle.load(f)
    else:
        cache = {}
    todo = sorted({s for s in df["smiles"].tolist() if s not in cache}, key=lambda x: (-len(x), x))
    if todo:
        with multiprocessing.get_context("spawn").Pool(jobs) as pool:
            for i, rec in enumerate(pool.imap_unordered(_featurize_fast, todo, chunksize=1)):
                cache[rec["smiles"]] = rec
                if (i + 1) % 200 == 0 or (i + 1) == len(todo):
                    print(f"      Featurized {i+1}/{len(todo)} molecules...", flush=True)
        with open(cache_file, "wb") as f:
            pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)

    splits_dir = DENGUE_DIR / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        for seed in SEEDS:
            sp_path = splits_dir / f"dengue_{split}_seed{seed}.json"
            if not sp_path.exists():
                folds = D.make_splits(df, "clf", split, seed, k=N_FOLDS)
                D.check_splits(df, folds, split)
                with open(sp_path, "w", encoding="utf-8") as f:
                    json.dump(folds, f)
    return cache


def _init_worker(cache_path: str, csv_path: str):
    global _WORKER_DATA
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(limits=2)
    except Exception:
        pass
    torch.set_num_threads(2)
    df = pd.read_csv(csv_path)
    with open(cache_path, "rb") as f:
        cache = pickle.load(f)
    recs = [cache[s] for s in df["smiles"]]
    X_fp = np.stack([r["ecfp"] for r in recs])
    y = df["y"].values.astype(np.float32)
    _WORKER_DATA = (recs, X_fp, y)


def _run_job(job: dict) -> dict:
    from molbench.engine import run_one

    recs, X_fp, y = _WORKER_DATA
    sp_path = DENGUE_DIR / "splits" / f"dengue_{job['split']}_seed{job['seed']}.json"
    with open(sp_path, "r", encoding="utf-8") as f:
        fold = json.load(f)[job["fold"]]

    res = run_one(
        job["model"],
        MODEL_CONFIGS[job["model"]],
        recs,
        X_fp,
        y,
        "clf",
        fold,
        job["seed"],
        max_epochs=60,
        patience=12,
        n_threads=2,
    )
    return {
        "model": job["model"],
        "split": job["split"],
        "seed": job["seed"],
        "fold": job["fold"],
        "roc_auc": res["roc_auc"],
        "pr_auc": res["pr_auc"],
        "f1": res["f1"],
        "val_roc_auc": res.get("val_roc_auc", np.nan),
        "n_params": res.get("n_params", 0),
        "epochs_run": res.get("epochs_run", 0),
        "wall_time_s": res.get("wall_time_s", 0.0),
    }


def train_final_compact_model(df: pd.DataFrame, cache: dict):
    """Train one final Compact ECFP+MAT Hybrid on seed 42 fold 0 and save checkpoint + metadata."""
    from molbench.engine import run_torch

    recs = [cache[s] for s in df["smiles"]]
    X_fp = np.stack([r["ecfp"] for r in recs])
    y = df["y"].values.astype(np.float32)
    sp_path = DENGUE_DIR / "splits" / "dengue_scaffold_seed42.json"
    with open(sp_path, "r", encoding="utf-8") as f:
        fold = json.load(f)[0]

    res = run_torch(
        "hybrid",
        MODEL_CONFIGS["hybrid"],
        recs,
        X_fp,
        y,
        "clf",
        fold,
        seed=42,
        max_epochs=60,
        patience=12,
        n_threads=4,
        return_model=True,
    )
    model = res.pop("model")
    ckpt_path = OUT_DIR / "dengue_compact_hybrid.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": MODEL_CONFIGS["hybrid"],
            "n_params": res["n_params"],
            "scaffold_fold0_metrics": res,
        },
        ckpt_path,
    )
    return res, ckpt_path


def main():
    t0 = time.time()
    n_workers = 4
    print(f"[1/4] Curating Dengue DENV-2 dataset (CHEMBL613966)...")
    df, log = curate_dengue_data()
    print(
        f"      Raw rows: {log['n_raw']} -> Clean molecules: {log['n_clean']} "
        f"(Positive <=10 uM: {log['positive_rate']*100:.1f}%, Scaffolds: {log['n_scaffolds']})"
    )

    print(f"[2/4] Featurizing molecules & building splits (workers={n_workers})...")
    t1 = time.time()
    cache = prepare_features_and_splits(df, jobs=n_workers)
    n_etkdg = sum(1 for s in df["smiles"] if cache[s]["conformer"] == "etkdg")
    print(f"      Featurized {len(df)} molecules in {time.time()-t1:.1f}s ({n_etkdg} 3D ETKDG, {len(df)-n_etkdg} 2D fallback)")

    jobs = [
        {"model": m, "split": sp, "seed": sd, "fold": fd}
        for m in ["rf", "svm", "gcn", "mat", "hybrid"]
        for sp in SPLITS
        for sd in SEEDS
        for fd in range(N_FOLDS)
    ]
    print(f"[3/4] Running {len(jobs)} parallel training jobs across {n_workers} workers...")
    t2 = time.time()
    ctx = multiprocessing.get_context("spawn")
    rows = []
    with ctx.Pool(
        n_workers,
        initializer=_init_worker,
        initargs=(str(DENGUE_DIR / "dengue_cache.pkl"), str(DENGUE_DIR / "dengue_clean.csv")),
    ) as pool:
        for i, row in enumerate(pool.imap_unordered(_run_job, jobs)):
            rows.append(row)
            if (i + 1) % 30 == 0 or (i + 1) == len(jobs):
                print(f"      Progress: {i+1}/{len(jobs)} runs finished ({time.time()-t2:.1f}s)")

    runs_df = pd.DataFrame(rows)
    runs_df.to_csv(OUT_DIR / "dengue_runs.csv", index=False)

    print(f"[4/4] Computing statistics & saving final Compact ECFP+MAT Hybrid...")
    from molbench import stats as S

    summary_rows = []
    for (split, model), g in runs_df.groupby(["split", "model"]):
        for metric in ["roc_auc", "pr_auc", "f1"]:
            x = g[metric].values.astype(float)
            lo, hi = S.t_ci(x)
            summary_rows.append({
                "split": split,
                "model": model,
                "metric": metric,
                "n": len(x),
                "mean": float(np.mean(x)),
                "std": float(np.std(x, ddof=1)),
                "ci95_low": lo,
                "ci95_high": hi,
                "n_params": int(g["n_params"].iloc[0]),
                "mean_wall_s": float(g["wall_time_s"].mean()),
            })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "dengue_summary.csv", index=False)

    # Paired tests vs MAT
    comp_rows = []
    for split in SPLITS:
        mat_df = runs_df[(runs_df["split"] == split) & (runs_df["model"] == "mat")].sort_values(["seed", "fold"])
        for model in ["rf", "svm", "gcn", "hybrid"]:
            other_df = runs_df[(runs_df["split"] == split) & (runs_df["model"] == model)].sort_values(["seed", "fold"])
            pt = S.paired_tests(other_df["roc_auc"].values, mat_df["roc_auc"].values)
            comp_rows.append({"split": split, "model": model, "vs": "mat", **pt})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_DIR / "dengue_vs_mat.csv", index=False)

    final_res, ckpt_path = train_final_compact_model(df, cache)
    print(f"      Saved compact hybrid checkpoint: {ckpt_path} ({final_res['n_params']:,} params)")
    print(f"\n=== DENGUE DENV-2 BENCHMARK SUMMARY ({time.time()-t0:.1f}s total) ===")
    piv = summary_df[summary_df["metric"] == "roc_auc"].pivot(index="model", columns="split", values="mean")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
