"""
Unified evaluation metrics & strict patient-level fold-isolation verifier.
"""
from math import log
from typing import Iterable, Sequence
import numpy as np
from scipy import stats

MSE_LN_MULTIPLIER = log(10.0) ** 2

def verify_fold_isolation(
    train_patients: Iterable[str],
    val_patients: Iterable[str],
    test_patients: Iterable[str],
    train_genes: Sequence[str] = None,
    test_genes: Sequence[str] = None,
) -> None:
    tr, va, te = set(train_patients), set(val_patients), set(test_patients)
    if (tr & te) or (va & te) or (tr & va):
        raise ValueError(f"Patient leakage detected: tr&te={tr&te}, va&te={va&te}, tr&va={tr&va}")
    if train_genes is not None and test_genes is not None:
        if list(train_genes) != list(test_genes):
            raise ValueError("Gene panel order mismatch between train and test splits.")

def pearson_per_gene(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    yc = yt - yt.mean(axis=0, keepdims=True)
    pc = yp - yp.mean(axis=0, keepdims=True)
    den = np.sqrt((yc ** 2).sum(axis=0) * (pc ** 2).sum(axis=0))
    ok = den > 1e-12
    r = np.zeros(yt.shape[1], dtype=np.float64)
    r[ok] = (yc[:, ok] * pc[:, ok]).sum(axis=0) / den[ok]
    return r

def evaluate_slide(y_true: np.ndarray, y_pred: np.ndarray, top_k: int = 50) -> dict:
    """Evaluate log10(1 + CP10K) matrices using the paper's MSE scale."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape != yp.shape or not yt.size:
        raise ValueError("Expected equal, nonempty (spots, genes) matrices")
    if top_k < 1 or not np.isfinite(yt).all() or not np.isfinite(yp).all():
        raise ValueError("Expected finite expression matrices and positive top_k")
    r = pearson_per_gene(yt, yp)
    k_eff = min(int(top_k), yt.shape[1])
    top_idx = np.argsort(-yt.mean(axis=0), kind="stable")[:k_eff]
    mse_log10 = float(np.mean((yt - yp) ** 2))
    mse_ln = mse_log10 * MSE_LN_MULTIPLIER
    return {
        "pcc_m": float(np.mean(r)),
        "pcc_h": float(np.mean(r[top_idx])),
        "mse": mse_ln,
        "mse_ln": mse_ln,
        "mse_log10": mse_log10,
    }

def paired_bootstrap_wilcoxon(ours: np.ndarray, base: np.ndarray, n_boot: int = 10000, seed: int = 42) -> dict:
    diff = np.asarray(ours, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    _, pval = stats.wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
    return {
        "mean_diff": float(diff.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "wins": int((diff > 0).sum()),
        "total": int(len(diff)),
        "wilcoxon_p": float(pval),
    }
