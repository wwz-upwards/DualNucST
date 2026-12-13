#!/usr/bin/env python3
"""
Unified 4-Cohort 6-Model Downstream Biological Fidelity Evaluation (Pure CPU).

Fixes C3, C4, C5, W1, W4 from the read-only protocol audit:
  1. Loads ALL 4 cohorts (HER2ST n=7, Alex n=6, HEST-ccRCC n=24, COLON MAP n=15)
     through `sealed_4cohort_loader.py` with SHA-256 verification, strict axis checks,
     and hard Table 2 sanity gate (zero branch mismatch, zero silent fallback).
  2. Fixes a SINGLE per-slide GT Top-50 gene panel (top-50 highest-variance non-constant
     GT genes) shared identically across all 6 models — constant predictions score 0.0
     instead of dropping hard genes, and per-model constant-gene counts are logged.
  3. Applies the EXACT same spatial domain (D_train-only StandardScaler + PCA(20) +
     test-slide KMeans K=4, seed=42) and DEG (dominant GT domain vs rest, ln logFC)
     protocol identically across ALL 4 cohorts (including HEST-ccRCC).
  4. Reports both raw two-sided paired Wilcoxon p-values (12-decimal rounded diffs)
     and Holm-Bonferroni adjusted p-values across the 5 baselines per metric.

Pure CPU. Strictly single-thread BLAS/OMP.
"""

import os
for _env in ("CUDA_VISIBLE_DEVICES",):
    os.environ[_env] = ""
for _env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_env] = "1"

import argparse
import json
import math
import time
import warnings
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import pearsonr, wilcoxon

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

import sealed_4cohort_loader as loader
from dualnucst.downstream import select_top_k_genes_by_measured_variance

warnings.filterwarnings("ignore", category=UserWarning)

LN10 = math.log(10.0)
DEFAULT_OUT_DIR = Path("outputs/downstream")
DOWNSTREAM_METRICS = ["top50_pcc", "coexpr_r", "ari", "nmi", "deg_recall50", "deg_jaccard", "deg_logfc_r"]
ALL_METRICS = ["pcc_m", "pcc_h", "mse_ln"] + DOWNSTREAM_METRICS


def safe_pearson_vec(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r, _ = pearsonr(a, b)
    return 0.0 if np.isnan(r) else float(r)


def fit_dtrain_pca_model(y_train: np.ndarray, n_pcs: int = 20, seed: int = 42) -> Dict[str, Any]:
    n_comp = min(n_pcs, y_train.shape[0] - 1, y_train.shape[1])
    scaler = StandardScaler()
    z_tr = scaler.fit_transform(y_train)
    pca = PCA(n_components=n_comp, svd_solver="randomized", random_state=seed)
    pca.fit(z_tr)
    return {"scaler": scaler, "pca": pca}


def transform_and_cluster(pca_model: Dict[str, Any], y_eval: np.ndarray, n_clusters: int = 4, seed: int = 42) -> np.ndarray:
    z_ev = pca_model["pca"].transform(pca_model["scaler"].transform(y_eval))
    return KMeans(n_clusters=n_clusters, n_init=20, random_state=seed).fit_predict(z_ev)


def compute_fixed_panel_coexpr_and_top50(
    y_gt: np.ndarray,
    y_pred: np.ndarray,
    panel_idx: np.ndarray,
) -> Dict[str, Any]:
    """Score Top-50 Spatial PCC and 50x50 Co-expression r on the EXACT shared GT gene panel."""
    gt_sub = y_gt[:, panel_idx]
    pr_sub = y_pred[:, panel_idx]
    n_const_pred = int(np.sum(pr_sub.std(axis=0) <= 1e-12))

    # Constant-prediction genes score 0.0 via gene_pcc_vector
    pccs = loader.gene_pcc_vector(gt_sub, pr_sub)
    top50_pcc = float(np.mean(pccs))

    with np.errstate(divide="ignore", invalid="ignore"):
        c_gt = np.corrcoef(gt_sub, rowvar=False)
        c_pr = np.corrcoef(pr_sub, rowvar=False)
    c_gt = np.nan_to_num(c_gt, nan=0.0, posinf=0.0, neginf=0.0)
    c_pr = np.nan_to_num(c_pr, nan=0.0, posinf=0.0, neginf=0.0)
    iu = np.triu_indices(len(panel_idx), k=1)
    coexpr_r = safe_pearson_vec(c_gt[iu], c_pr[iu])
    return {
        "top50_pcc": top50_pcc,
        "coexpr_r": coexpr_r,
        "panel_size": int(len(panel_idx)),
        "n_const_pred_in_panel": n_const_pred,
    }


def compute_deg_metrics(y_gt: np.ndarray, y_pred: np.ndarray, gt_domains: np.ndarray, top_k: int = 50) -> Dict[str, float]:
    vals, counts = np.unique(gt_domains, return_counts=True)
    order = np.argsort(-counts, kind="stable")
    dom = vals[order[0]]
    for idx in order:
        frac = counts[idx] / len(gt_domains)
        if 0.10 <= frac <= 0.90:
            dom = vals[idx]
            break
    m1 = gt_domains == dom
    m0 = ~m1
    if m1.sum() < 5 or m0.sum() < 5:
        return {"deg_recall50": 0.0, "deg_jaccard": 0.0, "deg_logfc_r": 0.0}

    lfc_gt = (y_gt[m1].mean(axis=0) - y_gt[m0].mean(axis=0)) * LN10
    lfc_pr = (y_pred[m1].mean(axis=0) - y_pred[m0].mean(axis=0)) * LN10

    k_eff = min(top_k, y_gt.shape[1])
    top_gt = set(np.argsort(-np.abs(lfc_gt), kind="stable")[:k_eff].tolist())
    top_pr = set(np.argsort(-np.abs(lfc_pr), kind="stable")[:k_eff].tolist())
    inter = len(top_gt & top_pr)
    union = len(top_gt | top_pr)
    return {
        "deg_recall50": inter / float(k_eff),
        "deg_jaccard": inter / float(max(union, 1)),
        "deg_logfc_r": safe_pearson_vec(lfc_gt, lfc_pr),
    }


def holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals, kind="stable")
    adj = np.zeros(m, dtype=np.float64)
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running = max(running, val)
        adj[idx] = running
    return adj.tolist()


def evaluate_cohort(cohort: str, manifest: Path, n_clusters: int = 4) -> Dict[str, Any]:
    t0 = time.time()
    print(f"\n[LOAD & VERIFY] {cohort} ...", flush=True)
    data = loader.load_sealed_cohort(cohort, manifest)
    folds = data["folds"]
    splits = data["splits"]
    slides = data["slides"]
    slide_to_fold = data["slide_to_fold"]
    gt_y = data["gt_y"]
    preds = data["preds"]
    genes = data["genes"]

    for m in loader.MODEL_ORDER:
        tc = data["table2_check"][m]
        print(
            f"  [TABLE2 PASS] {m:8s}: PCC(M)={tc['pcc_m']:.4f} | PCC(H)={tc['pcc_h']:.4f} | "
            f"MSE_ln={tc['mse_ln']:.4f} (max_delta={tc['max_delta']:.2e})",
            flush=True,
        )

    # Fit D_train-only PCA(20) per fold & compute fixed GT domains + fixed GT Top-50 panel per slide
    fold_pca: Dict[str, Dict[str, Any]] = {}
    for fold in folds:
        tr_slides = splits[fold][0]
        y_tr = np.vstack([gt_y[s] for s in tr_slides])
        fold_pca[fold] = fit_dtrain_pca_model(y_tr, n_pcs=20, seed=42)
        del y_tr

    gt_domains: Dict[str, np.ndarray] = {}
    fixed_panels: Dict[str, np.ndarray] = {}
    for s in slides:
        fold = slide_to_fold[s]
        gt_domains[s] = transform_and_cluster(fold_pca[fold], gt_y[s], n_clusters=n_clusters, seed=42)
        fixed_panels[s] = select_top_k_genes_by_measured_variance(gt_y[s], top_k=50)

    per_model_slide: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in loader.MODEL_ORDER}
    per_model_patient: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in loader.MODEL_ORDER}

    for m in loader.MODEL_ORDER:
        fold_buckets = defaultdict(list)
        for s in slides:
            fold = slide_to_fold[s]
            y_gt = gt_y[s]
            y_pr = preds[m][s]
            t2 = loader.eval_table2_slide(y_gt, y_pr)
            co = compute_fixed_panel_coexpr_and_top50(y_gt, y_pr, fixed_panels[s])
            pr_dom = transform_and_cluster(fold_pca[fold], y_pr, n_clusters=n_clusters, seed=42)
            ari = float(adjusted_rand_score(gt_domains[s], pr_dom))
            nmi = float(normalized_mutual_info_score(gt_domains[s], pr_dom))
            dg = compute_deg_metrics(y_gt, y_pr, gt_domains[s], top_k=50)
            rec = {**t2, **co, "ari": ari, "nmi": nmi, **dg}
            per_model_slide[m][s] = rec
            fold_buckets[fold].append(rec)

        for fold in folds:
            per_model_patient[m][fold] = {
                mk: float(np.mean([r[mk] for r in fold_buckets[fold]])) for mk in ALL_METRICS
            }

    # Cohort-level summary (patient-equal mean +/- sample SD)
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for m in loader.MODEL_ORDER:
        summary[m] = {}
        for mk in ALL_METRICS:
            vals = np.array([per_model_patient[m][f][mk] for f in folds], dtype=np.float64)
            summary[m][mk] = {
                "mean": float(np.mean(vals)),
                "sd": float(np.std(vals, ddof=1)),
                "n": len(folds),
            }

    # Paired Wilcoxon signed-rank + Holm across 5 baselines (12-decimal rounded diffs)
    wilcoxon_rows = []
    for mk in DOWNSTREAM_METRICS:
        o_vals = np.array([per_model_patient["Ours"][f][mk] for f in folds], dtype=np.float64)
        raw_p, tmp = [], []
        for b in loader.MODEL_ORDER[1:]:
            b_vals = np.array([per_model_patient[b][f][mk] for f in folds], dtype=np.float64)
            diff = np.round(o_vals - b_vals, 12)
            wins = int(np.sum(diff > 0))
            if np.all(diff == 0.0):
                pv = 1.0
            else:
                _, pv = wilcoxon(diff, alternative="two-sided")
            raw_p.append(float(pv))
            tmp.append((b, wins, float(np.mean(diff)), float(np.median(diff)), float(pv)))
        for (b, wins, md, med, pv), hp in zip(tmp, holm_adjust(raw_p)):
            wilcoxon_rows.append({
                "metric": mk,
                "baseline": b,
                "n": len(folds),
                "wins": wins,
                "mean_diff": md,
                "median_diff": med,
                "p_two_sided": pv,
                "p_holm": hp,
            })

    print(f"  [DONE] {cohort} ({len(folds)} patients, {len(slides)} slides) in {time.time() - t0:.1f}s", flush=True)
    return {
        "cohort": cohort,
        "n_patients": len(folds),
        "n_slides": len(slides),
        "n_genes": len(genes),
        "patients": folds,
        "protocol": {
            "top50_panel": "FIXED_GT_TOP50_BY_VARIANCE_SHARED_ACROSS_ALL_6_MODELS",
            "constant_pred_gene_policy": "SCORED_AS_0.0_NOT_DROPPED",
            "spatial_domains": f"D_TRAIN_ONLY_SCALER_PCA20_TEST_KMEANS_K{n_clusters}_SEED42",
            "deg_definition": "DOMINANT_GT_DOMAIN_VS_REST_LN_LOGFC_TOP50_ABS",
            "wilcoxon_diff_rounding": "12_DECIMALS_TWO_SIDED_HOLM_5_BASELINES",
        },
        "table2_check": data["table2_check"],
        "summary": summary,
        "wilcoxon": wilcoxon_rows,
        "per_patient": per_model_patient,
        "per_slide": per_model_slide,
        "provenance": data["provenance"],
    }


def write_markdown_summary(all_results: Dict[str, Any], out_path: Path):
    lines = [
        "# Unified 4-Cohort 6-Model Downstream Evaluation (reproducible release)",
        "",
        "Protocol (100% identical across all 4 cohorts, n=52 patients, 89 slides):",
        "- **Predictions**: Single sealed manifest with SHA-256 + strict axis checks + hard Table 2 gate (`max_delta <= 2e-4`).",
        "- **Bi-Graph**: Bit-exact `DualNucST_release/dualnucst/bigraph.py` (Gaussian kernel + mean symmetrization, `D_train`-only `U_32`).",
        "- **Top-50 & Co-expression**: Fixed per-slide GT Top-50 gene panel (by GT variance) shared identically across all 6 models; constant predictions score `0.0`.",
        "- **Spatial Domains & DEG**: `D_train`-only StandardScaler + PCA(20) + test-slide KMeans (`K=4`, `seed=42`); dominant GT domain vs rest `ln` logFC.",
        "",
    ]
    for cohort in loader.COHORTS:
        res = all_results[cohort]
        lines += [
            f"## {cohort} (n={res['n_patients']} patients, {res['n_slides']} slides, {res['n_genes']} genes)",
            "",
            "| Model | Top-50 PCC | Co-expr r | ARI | NMI | DEG Rec@50 | DEG Jaccard | DEG logFC r |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for m in loader.MODEL_ORDER:
            s = res["summary"][m]
            lines.append(
                f"| {m} | {s['top50_pcc']['mean']:.4f} ± {s['top50_pcc']['sd']:.4f} | "
                f"{s['coexpr_r']['mean']:.4f} ± {s['coexpr_r']['sd']:.4f} | "
                f"{s['ari']['mean']:.4f} ± {s['ari']['sd']:.4f} | "
                f"{s['nmi']['mean']:.4f} ± {s['nmi']['sd']:.4f} | "
                f"{s['deg_recall50']['mean']:.4f} ± {s['deg_recall50']['sd']:.4f} | "
                f"{s['deg_jaccard']['mean']:.4f} ± {s['deg_jaccard']['sd']:.4f} | "
                f"{s['deg_logfc_r']['mean']:.4f} ± {s['deg_logfc_r']['sd']:.4f} |"
            )
        lines.append("")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    t_all = time.time()
    ap = argparse.ArgumentParser(description="Unified 4-Cohort 6-Model Downstream Evaluation (Pure CPU)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--cohorts", type=str, default="HER2ST,Alex,HEST-ccRCC,COLON MAP")
    ap.add_argument("--n-clusters", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    target_cohorts = [c.strip() for c in args.cohorts.split(",") if c.strip()]

    all_results = {}
    for cohort in target_cohorts:
        all_results[cohort] = evaluate_cohort(cohort, args.manifest, n_clusters=args.n_clusters)

    receipt_path = args.out_dir / "unified_4cohort_downstream_receipt.json"
    receipt_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    md_path = args.out_dir / "unified_4cohort_downstream_summary.md"
    write_markdown_summary(all_results, md_path)

    print(f"\n[ALL DONE] Saved receipt -> {receipt_path}", flush=True)
    print(f"[ALL DONE] Saved summary -> {md_path} (total {time.time() - t_all:.1f}s)", flush=True)
    print("\n" + md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()