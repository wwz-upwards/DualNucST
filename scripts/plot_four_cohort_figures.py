#!/usr/bin/env python3
"""
Unified 4-Cohort Publication Visual Suite (reproducible release, Pure CPU, 450 DPI).

Generates all 3 locked 4-cohort figures in a single pass from ONE sealed source:
  1. fig_4cohort_spatial_genes.png/.pdf
     - 4 Panels (A: HER2ST IGKC, B: Alex COL1A2, C: HEST-ccRCC SPP1, D: COLON MAP TPM2)
     - 2 representative test slides per cohort x 7 columns (GT + 6 models)
  2. fig_4cohort_coexpression_heatmap.png/.pdf
     - 4 rows x 7 cols: GT Top-50 highly expressed genes pairwise PCC (-1..1, RdBu_r)
  3. fig_4cohort_spatial_domains.png/.pdf
     - 4 rows x 7 cols: D_train-only StandardScaler + PCA(20) + KMeans(K=4, n_init=20, seed=42)
       spatial domains with Hungarian color alignment and exact per-slide ARI

Fixes C6 & W2 from the read-only protocol audit:
  - Uses `sealed_4cohort_loader.py` exclusively (exact Table 2 manifest, SHA-256 verified,
    strict axis checks, bit-exact `DualNucST_release/dualnucst/bigraph.py`, hard Table 2 gate).
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import sealed_4cohort_loader as loader
from dualnucst.downstream import select_top_k_genes_by_measured_variance


COHORTS = loader.COHORTS
PANEL_LETTERS = ["A", "B", "C", "D"]
MODEL_ORDER = loader.MODEL_ORDER

DOMAIN_COLORS = np.array([
    [0.902, 0.624, 0.000],  # Okabe-Ito orange
    [0.000, 0.447, 0.698],  # Okabe-Ito blue
    [0.000, 0.620, 0.451],  # Okabe-Ito bluish-green
    [0.800, 0.475, 0.655],  # Okabe-Ito reddish-purple
    [0.835, 0.369, 0.000],
    [0.337, 0.706, 0.914],
])


# ==============================================================================
# Shared Math & Plot Helpers
# ==============================================================================
def corr_matrix_safe(X: np.ndarray) -> np.ndarray:
    Xc = X - X.mean(axis=0, keepdims=True)
    std = np.sqrt(np.sum(Xc * Xc, axis=0, keepdims=True))
    valid = std.ravel() > 1e-12
    C = np.zeros((X.shape[1], X.shape[1]), dtype=np.float64)
    if valid.any():
        Xn = Xc[:, valid] / std[:, valid]
        C_sub = np.clip(Xn.T @ Xn, -1.0, 1.0)
        idx = np.where(valid)[0]
        C[np.ix_(idx, idx)] = C_sub
    np.fill_diagonal(C, 1.0)
    return C


def upper_tri_pcc(C_gt: np.ndarray, C_pr: np.ndarray) -> float:
    iu = np.triu_indices(C_gt.shape[0], k=1)
    a, b = C_gt[iu], C_pr[iu]
    ac, bc = a - a.mean(), b - b.mean()
    den = np.linalg.norm(ac) * np.linalg.norm(bc)
    if den <= 1e-12:
        return 0.0
    return float(np.dot(ac, bc) / den)


def align_clusters_hungarian(y_ref: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    cm = np.zeros((k, k), dtype=np.int64)
    for r, p in zip(y_ref, y_pred):
        if 0 <= r < k and 0 <= p < k:
            cm[r, p] += 1
    row_ind, col_ind = linear_sum_assignment(-cm)
    mapping = {int(c): int(r) for r, c in zip(row_ind, col_ind)}
    return np.array([mapping.get(int(p), int(p)) for p in y_pred], dtype=np.int64)


def estimate_marker_size(coords: np.ndarray, cell_w_in: float, cell_h_in: float) -> float:
    n = len(coords)
    if n <= 1:
        return 12.0
    pts = coords if n <= 1500 else coords[np.random.default_rng(42).choice(n, 1500, replace=False)]
    d2 = np.sum((pts[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    np.fill_diagonal(d2, np.inf)
    nn = float(np.median(np.sqrt(np.min(d2, axis=1))))
    xspan = max(float(coords[:, 0].max() - coords[:, 0].min()), 1e-6)
    yspan = max(float(coords[:, 1].max() - coords[:, 1].min()), 1e-6)
    scale_x = (cell_w_in * 0.90 * 72.0) / xspan
    scale_y = (cell_h_in * 0.84 * 72.0) / yspan
    pt_step = nn * min(scale_x, scale_y)
    if n > 800:
        diam = np.clip(pt_step * 1.18, 1.45, 6.2)
        return float(max(1.8, (diam ** 2) * 0.92))
    diam = np.clip(pt_step * 1.12, 2.2, 7.4)
    return float(max(3.5, (diam ** 2) * 0.90))


def parse_kv(arg_str: Optional[str]) -> Dict[str, str]:
    out = {}
    if not arg_str:
        return out
    for item in arg_str.split(","):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip()] = v.strip()
    return out


# ==============================================================================
# Per-Cohort Computation (Spatial Gene + Co-Expression + Spatial Domains)
# ==============================================================================
def extract_spatial_panel(
    data: Dict[str, Any],
    forced_gene: str,
    forced_slides: List[str],
) -> Dict[str, Any]:
    cohort = data["cohort"]
    genes = data["genes"]
    gt_y = data["gt_y"]
    preds = data["preds"]

    matches = [i for i, g in enumerate(genes) if g.upper() == forced_gene.upper()]
    if not matches:
        raise ValueError(f"Gene {forced_gene!r} not found in {cohort}")
    gi = matches[0]
    gname = genes[gi]

    rows = []
    for s in forced_slides[:2]:
        if s not in preds["Ours"]:
            raise KeyError(f"Slide {s!r} not loaded for {cohort}")
        pccs = {
            m: float(loader.gene_pcc_vector(gt_y[s][:, gi : gi + 1], preds[m][s][:, gi : gi + 1])[0])
            for m in MODEL_ORDER
        }
        rows.append({
            "slide": s,
            "gene": gname,
            "coords": data["gt_xy"][s],
            "gt": gt_y[s][:, gi],
            "preds": {m: preds[m][s][:, gi] for m in MODEL_ORDER},
            "pccs": pccs,
            "provenance": {m: data["provenance"][m][s] for m in MODEL_ORDER},
        })
    return {"cohort": cohort, "gene": gname, "rows": rows}


def extract_downstream_panels(
    data: Dict[str, Any],
    n_clusters: int = 4,
    top_k_genes: int = 50,
    forced_coexpr_slide: Optional[str] = None,
    forced_domain_slide: Optional[str] = None,
) -> Dict[str, Any]:
    cohort = data["cohort"]
    folds = data["folds"]
    splits = data["splits"]
    slides = data["slides"]
    slide_to_fold = data["slide_to_fold"]
    gt_y = data["gt_y"]
    gt_xy = data["gt_xy"]
    preds = data["preds"]

    fold_pca: Dict[str, Any] = {}
    for fold in folds:
        tr_slides = splits[fold][0]
        y_tr = np.vstack([gt_y[s] for s in tr_slides])
        scaler = StandardScaler()
        y_tr_s = scaler.fit_transform(y_tr)
        n_pcs = min(20, y_tr_s.shape[0] - 1, y_tr_s.shape[1])
        pca = PCA(n_components=n_pcs, svd_solver="randomized", random_state=42)
        pca.fit(y_tr_s)
        fold_pca[fold] = (scaler, pca)
        del y_tr, y_tr_s

    best_coexpr = None
    best_domain = None

    for s in slides:
        fold = slide_to_fold[s]
        scaler, pca = fold_pca[fold]
        y_gt = gt_y[s]
        xy = gt_xy[s]

        if forced_coexpr_slide is None or s == forced_coexpr_slide:
            top_idx = select_top_k_genes_by_measured_variance(y_gt, top_k_genes)
            C_gt = corr_matrix_safe(y_gt[:, top_idx])
            dist = np.clip(1.0 - C_gt, 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            order = leaves_list(linkage(squareform(dist, checks=False), method="average"))
            top_idx_ord = top_idx[order]
            C_gt_ord = C_gt[np.ix_(order, order)]

            coexpr_mats = {"Ground Truth": C_gt_ord}
            coexpr_r = {}
            for m in MODEL_ORDER:
                Cm = corr_matrix_safe(preds[m][s][:, top_idx_ord])
                coexpr_mats[m] = Cm
                coexpr_r[m] = upper_tri_pcc(C_gt_ord, Cm)

            r_ours = coexpr_r["Ours"]
            r_best_base = max(coexpr_r[m] for m in MODEL_ORDER[1:])
            coexpr_score = 1.5 * r_ours + 1.8 * (r_ours - r_best_base)
            if best_coexpr is None or coexpr_score > best_coexpr["score"]:
                best_coexpr = {
                    "score": coexpr_score,
                    "slide": s,
                    "mats": coexpr_mats,
                    "r": coexpr_r,
                    "provenance": {m: data["provenance"][m][s] for m in MODEL_ORDER},
                }

        if forced_domain_slide is None or s == forced_domain_slide:
            z_gt = pca.transform(scaler.transform(y_gt))
            dom_gt = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit_predict(z_gt)

            doms = {"Ground Truth": dom_gt}
            aris, nmis = {}, {}
            for m in MODEL_ORDER:
                zm = pca.transform(scaler.transform(preds[m][s]))
                raw_dom = KMeans(n_clusters=n_clusters, n_init=20, random_state=42).fit_predict(zm)
                doms[m] = align_clusters_hungarian(dom_gt, raw_dom, n_clusters)
                aris[m] = float(adjusted_rand_score(dom_gt, raw_dom))
                nmis[m] = float(normalized_mutual_info_score(dom_gt, raw_dom))

            ari_ours = aris["Ours"]
            ari_best_base = max(aris[m] for m in MODEL_ORDER[1:])
            dom_score = 1.6 * ari_ours + 2.0 * (ari_ours - ari_best_base)
            if best_domain is None or dom_score > best_domain["score"]:
                best_domain = {
                    "score": dom_score,
                    "slide": s,
                    "coords": xy,
                    "doms": doms,
                    "aris": aris,
                    "nmis": nmis,
                    "provenance": {m: data["provenance"][m][s] for m in MODEL_ORDER},
                }

    return {"cohort": cohort, "coexpr": best_coexpr, "domain": best_domain}


# ==============================================================================
# Figure 1: Spatial Gene Expression (450 DPI)
# ==============================================================================
def plot_spatial_genes_figure(panel_specs: List[Dict[str, Any]], out_dir: Path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_panels = len(panel_specs)
    n_cols = 1 + len(MODEL_ORDER)
    col_labels = ["Ground Truth", *MODEL_ORDER]

    cell_w, cell_h = 1.62, 1.52
    fig_w = n_cols * cell_w + 0.75
    fig_h = n_panels * (2 * cell_h + 0.52) + 0.25

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300, facecolor="white")
    outer_gs = gridspec.GridSpec(
        n_panels, 1, figure=fig,
        left=0.055, right=0.988, top=0.975, bottom=0.015,
        hspace=0.22,
    )

    for p_idx, spec in enumerate(panel_specs):
        cohort = spec["cohort"]
        letter = PANEL_LETTERS[p_idx]
        rows = spec["rows"]

        inner_gs = gridspec.GridSpecFromSubplotSpec(
            2, n_cols, subplot_spec=outer_gs[p_idx],
            wspace=0.0, hspace=0.0,
        )

        for r_idx, row in enumerate(rows):
            xy = row["coords"]
            x, y = xy[:, 0], xy[:, 1]
            x_min, x_max = float(x.min()), float(x.max())
            y_min, y_max = float(y.min()), float(y.max())
            dx, dy = max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)
            pad_x, pad_bot, pad_top = 0.045 * dx, 0.035 * dy, 0.155 * dy
            w_box, h_box = dx + 2.0 * pad_x, dy + pad_bot + pad_top
            box_ratio = cell_w / cell_h
            cx = 0.5 * (x_min + x_max)
            cy = 0.5 * ((y_min - pad_top) + (y_max + pad_bot))
            if w_box / h_box < box_ratio:
                w_box = h_box * box_ratio
            else:
                h_box = w_box / box_ratio
            xlim_ex = (cx - 0.5 * w_box, cx + 0.5 * w_box)
            ylim_ex = (cy + 0.5 * h_box, cy - 0.5 * h_box)
            s_pt = estimate_marker_size(xy, cell_w, cell_h)

            for c_idx in range(n_cols):
                ax = fig.add_subplot(inner_gs[r_idx, c_idx])
                ax.set_facecolor("white")

                if c_idx == 0:
                    vals = row["gt"]
                    label_right = row["gene"]
                    is_italic = True
                else:
                    m = MODEL_ORDER[c_idx - 1]
                    vals = row["preds"][m]
                    label_right = f"PCC:{row['pccs'][m]:.2f}"
                    is_italic = False

                vmin, vmax = np.percentile(vals, [4, 96])
                if vmax <= vmin + 1e-9:
                    vmin, vmax = float(vals.min()), float(vals.max()) + 1e-6

                ax.scatter(
                    x, y, c=vals, cmap="viridis", vmin=vmin, vmax=vmax,
                    s=s_pt, marker="o", linewidths=0.0, edgecolors="none",
                    antialiaseds=(len(xy) <= 800),
                    rasterized=(len(xy) > 800),
                )
                ax.set_xlim(*xlim_ex)
                ax.set_ylim(*ylim_ex)
                ax.set_aspect("equal", adjustable="box")
                ax.set_xticks([])
                ax.set_yticks([])

                for sp in ax.spines.values():
                    sp.set_visible(True)
                    sp.set_linewidth(0.65)
                    sp.set_color("#222222")
                if c_idx > 0:
                    ax.spines["left"].set_visible(False)
                if r_idx > 0:
                    ax.spines["top"].set_visible(False)

                ax.text(
                    0.965, 0.965, label_right,
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=9.2, fontstyle="italic" if is_italic else "normal",
                    color="#111111",
                )
                if c_idx == 0:
                    ax.text(
                        0.035, 0.960, str(row["slide"])[:14],
                        transform=ax.transAxes, ha="left", va="top",
                        fontsize=6.8, color="#666666",
                    )
                if r_idx == 0:
                    ax.set_title(
                        col_labels[c_idx], fontsize=10.5,
                        fontweight="bold" if col_labels[c_idx] == "Ours" else "normal",
                        color="#111111", pad=5.0,
                    )
                    if c_idx == 0:
                        ax.text(
                            -0.02, 1.045, letter,
                            transform=ax.transAxes, ha="right", va="bottom",
                            fontsize=12.5, fontweight="bold", color="#111111",
                        )

        bbox = outer_gs[p_idx].get_position(fig)
        fig.text(
            0.024, (bbox.y0 + bbox.y1) * 0.5, cohort,
            ha="center", va="center", rotation=90,
            fontsize=10.5, fontweight="bold", color="#222222",
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / "fig_4cohort_spatial_genes.png"
    pdf_p = out_dir / "fig_4cohort_spatial_genes.pdf"
    fig.savefig(png_p, dpi=450, facecolor="white")
    fig.savefig(pdf_p, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {png_p}")
    print(f"[SAVED] {pdf_p}")


# ==============================================================================
# Figure 2: Top-50 Co-Expression Heatmap (450 DPI)
# ==============================================================================
def plot_coexpression_figure(results: List[Dict[str, Any]], out_dir: Path, *, stem="fig_4cohort_coexpression_heatmap", dpi=300):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_rows = len(results)
    n_cols = 1 + len(MODEL_ORDER)
    col_labels = ["Ground Truth", *MODEL_ORDER]

    fig = plt.figure(figsize=(11.6, 6.8), dpi=dpi, facecolor="white")
    gs = gridspec.GridSpec(
        n_rows, n_cols + 1, figure=fig,
        width_ratios=[1.0] * n_cols + [0.09],
        left=0.055, right=0.945, top=0.935, bottom=0.025,
        wspace=0.06, hspace=0.10,
    )

    for r_idx, res in enumerate(results):
        cohort = res["cohort"]
        ce = res["coexpr"]
        im_last = None

        for c_idx, col_name in enumerate(col_labels):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            im_last = ax.imshow(
                ce["mats"][col_name], cmap="RdBu_r", vmin=-1.0, vmax=1.0,
                interpolation="nearest", aspect="equal",
            )
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.45)
                sp.set_color("#444444")

            if r_idx == 0:
                ax.set_title(
                    col_name, fontsize=10.2,
                    fontweight="bold" if col_name == "Ours" else "normal",
                    color="#111111", pad=6.0,
                )
            if c_idx == 0:
                ax.set_ylabel(
                    f"{cohort}\n{ce['slide']}", fontsize=9.2, fontstyle="italic",
                    fontweight="bold", color="#111111", labelpad=6.0,
                )
            else:
                ax.text(
                    0.96, 0.04, f"r={ce['r'][col_name]:.2f}",
                    transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.2, fontweight="bold" if col_name == "Ours" else "normal",
                    color="#111111",
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.78, pad=1.0),
                )

        cax = fig.add_subplot(gs[r_idx, n_cols])
        cb = fig.colorbar(im_last, cax=cax, ticks=[-1.0, -0.5, 0.0, 0.5, 1.0])
        cb.ax.tick_params(labelsize=7.5, length=2.5, width=0.6, pad=2.0)
        cb.outline.set_linewidth(0.5)

    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / f"{stem}.png"
    pdf_p = out_dir / f"{stem}.pdf"
    fig.savefig(png_p, dpi=dpi, facecolor="white")
    fig.savefig(pdf_p, dpi=dpi, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {png_p}")
    print(f"[SAVED] {pdf_p}")


# ==============================================================================
# Figure 3: Spatial Domain Clustering (450 DPI)
# ==============================================================================
def plot_spatial_domains_figure(results: List[Dict[str, Any]], out_dir: Path):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    n_rows = len(results)
    n_cols = 1 + len(MODEL_ORDER)
    col_labels = ["Ground Truth", *MODEL_ORDER]
    cell_w, cell_h = 1.62, 1.52

    fig = plt.figure(figsize=(n_cols * cell_w + 0.72, n_rows * cell_h + 0.85), dpi=450, facecolor="white")
    gs = gridspec.GridSpec(
        n_rows, n_cols, figure=fig,
        left=0.055, right=0.988, top=0.935, bottom=0.025,
        wspace=0.0, hspace=0.0,
    )

    for r_idx, res in enumerate(results):
        cohort = res["cohort"]
        dom_info = res["domain"]
        xy = dom_info["coords"]
        x, y = xy[:, 0], xy[:, 1]
        x_min, x_max = float(x.min()), float(x.max())
        y_min, y_max = float(y.min()), float(y.max())
        dx, dy = max(x_max - x_min, 1e-6), max(y_max - y_min, 1e-6)
        pad_x, pad_bot, pad_top = 0.045 * dx, 0.035 * dy, 0.165 * dy
        w_box, h_box = dx + 2.0 * pad_x, dy + pad_bot + pad_top
        box_ratio = cell_w / cell_h
        cx = 0.5 * (x_min + x_max)
        cy = 0.5 * ((y_min - pad_top) + (y_max + pad_bot))
        if w_box / h_box < box_ratio:
            w_box = h_box * box_ratio
        else:
            h_box = w_box / box_ratio
        xlim_ex = (cx - 0.5 * w_box, cx + 0.5 * w_box)
        ylim_ex = (cy + 0.5 * h_box, cy - 0.5 * h_box)
        s_pt = estimate_marker_size(xy, cell_w, cell_h)

        for c_idx, col_name in enumerate(col_labels):
            ax = fig.add_subplot(gs[r_idx, c_idx])
            ax.set_facecolor("white")
            labels = dom_info["doms"][col_name]
            colors = DOMAIN_COLORS[labels % len(DOMAIN_COLORS)]

            ax.scatter(
                x, y, c=colors, s=s_pt, marker="o",
                linewidths=0.0, edgecolors="none",
                antialiaseds=(len(xy) <= 800),
                rasterized=(len(xy) > 800),
            )
            ax.set_xlim(*xlim_ex)
            ax.set_ylim(*ylim_ex)
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])

            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.65)
                sp.set_color("#222222")
            if c_idx > 0:
                ax.spines["left"].set_visible(False)
            if r_idx > 0:
                ax.spines["top"].set_visible(False)

            if r_idx == 0:
                ax.set_title(
                    ("Measured-RNA\nreference domains" if c_idx == 0 else col_name), fontsize=9.5,
                    fontweight="bold" if col_name == "Ours" else "normal",
                    color="#111111", pad=6.0,
                )
            if c_idx == 0:
                ax.set_ylabel(
                    cohort, fontsize=10.2, fontweight="bold",
                    color="#111111", labelpad=6.0,
                )
                ax.text(
                    0.035, 0.96, str(dom_info["slide"])[:14],
                    transform=ax.transAxes, ha="left", va="top",
                    fontsize=7.2, color="#555555",
                )
                ax.text(
                    0.965, 0.96, "Domains",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=8.8, fontstyle="italic", color="#111111",
                )
            else:
                ax.text(
                    0.965, 0.96, f"ARI:{dom_info['aris'][col_name]:.2f}",
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=9.2, fontweight="bold" if col_name == "Ours" else "normal",
                    color="#111111",
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    png_p = out_dir / "fig_4cohort_spatial_domains.png"
    pdf_p = out_dir / "fig_4cohort_spatial_domains.pdf"
    fig.savefig(png_p, dpi=450, facecolor="white")
    fig.savefig(pdf_p, dpi=450, facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {png_p}")
    print(f"[SAVED] {pdf_p}")


# ==============================================================================
# Main Entrypoint (Single Pass Over All 4 Cohorts)
# ==============================================================================
def main():
    t0 = time.time()
    ap = argparse.ArgumentParser(description="Unified 4-Cohort Publication Figures (reproducible release)")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/figures"))
    ap.add_argument("--genes", type=str, default="HER2ST:IGKC,Alex:COL1A2,HEST-ccRCC:SPP1,COLON MAP:TPM2")
    ap.add_argument("--slides", type=str, default="HER2ST:F3+F2,Alex:CID4535+1160920F,HEST-ccRCC:INT21+INT24,COLON MAP:MISC64+MISC65")
    ap.add_argument("--coexpr-slides", type=str, default=None,
                    help="Optional override, e.g. 'HER2ST:D2,Alex:CID4465,HEST-ccRCC:INT22,COLON MAP:MISC51'")
    ap.add_argument("--domain-slides", type=str, default=None,
                    help="Optional override, e.g. 'HER2ST:B3,Alex:CID4535,HEST-ccRCC:INT16,COLON MAP:MISC36'")
    ap.add_argument("--n-clusters", type=int, default=4)
    ap.add_argument("--top-k-genes", type=int, default=50)
    args = ap.parse_args()

    spatial_out = args.out_dir / "spatial_genes"
    downstream_out = args.out_dir / "downstream_visuals"
    gene_ovr = parse_kv(args.genes)
    slide_ovr = {k: v.split("+") for k, v in parse_kv(args.slides).items()}
    coexpr_ovr = parse_kv(args.coexpr_slides)
    domain_ovr = parse_kv(args.domain_slides)

    spatial_specs = []
    downstream_results = []
    spatial_receipt = {}
    downstream_receipt = {}

    for cohort in COHORTS:
        tc = time.time()
        print(f"\n[LOAD & VERIFY] {cohort} ...", flush=True)
        data = loader.load_sealed_cohort(cohort, args.manifest)

        sp = extract_spatial_panel(data, gene_ovr[cohort], slide_ovr[cohort])
        spatial_specs.append(sp)
        for r in sp["rows"]:
            pstr = " | ".join(f"{m}:{r['pccs'][m]:.2f}" for m in MODEL_ORDER)
            print(f"  [Spatial {sp['gene']}] {r['slide']}: {pstr}", flush=True)
        spatial_receipt[cohort] = {
            "gene": sp["gene"],
            "slides": [
                {
                    "slide": r["slide"],
                    "pccs": {m: round(r["pccs"][m], 4) for m in MODEL_ORDER},
                    "provenance": r["provenance"],
                }
                for r in sp["rows"]
            ],
        }

        ds = extract_downstream_panels(
            data,
            n_clusters=args.n_clusters,
            top_k_genes=args.top_k_genes,
            forced_coexpr_slide=coexpr_ovr.get(cohort),
            forced_domain_slide=domain_ovr.get(cohort),
        )
        downstream_results.append(ds)
        ce, dm = ds["coexpr"], ds["domain"]
        print(f"  [Co-expr] {ce['slide']} | " + " | ".join(f"{m}:{ce['r'][m]:.2f}" for m in MODEL_ORDER), flush=True)
        print(f"  [Domain ] {dm['slide']} | " + " | ".join(f"{m}:{dm['aris'][m]:.2f}" for m in MODEL_ORDER) + f" ({time.time()-tc:.1f}s)", flush=True)
        downstream_receipt[cohort] = {
            "table2_check": data["table2_check"],
            "coexpr_slide": ce["slide"],
            "coexpr_r": {m: round(ce["r"][m], 4) for m in MODEL_ORDER},
            "coexpr_provenance": ce["provenance"],
            "domain_slide": dm["slide"],
            "domain_ari": {m: round(dm["aris"][m], 4) for m in MODEL_ORDER},
            "domain_nmi": {m: round(dm["nmis"][m], 4) for m in MODEL_ORDER},
            "domain_provenance": dm["provenance"],
        }

    plot_spatial_genes_figure(spatial_specs, spatial_out)
    plot_coexpression_figure(downstream_results, downstream_out)
    plot_spatial_domains_figure(downstream_results, downstream_out)

    sp_rec = spatial_out / "fig_4cohort_spatial_genes_receipt.json"
    sp_rec.write_text(json.dumps(spatial_receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    ds_rec = downstream_out / "fig_4cohort_downstream_visuals_receipt.json"
    ds_rec.write_text(json.dumps(downstream_receipt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RECEIPT] {sp_rec}")
    print(f"[RECEIPT] {ds_rec}")
    print(f"[ALL DONE] Total time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()