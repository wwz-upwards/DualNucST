import numpy as np


def select_top_k_genes_by_measured_variance(measured, top_k=50):
    """Return an identical per-slide panel for every model and plot."""
    y = np.asarray(measured, dtype=np.float64)
    if y.ndim != 2 or not y.size or top_k < 1 or not np.isfinite(y).all():
        raise ValueError("Expected nonempty, finite measured expression and positive top_k")
    valid = np.flatnonzero(y.std(axis=0) > 1e-12)
    if len(valid) < 5:
        raise ValueError(f"Too few non-constant measured genes ({len(valid)})")
    order = np.argsort(-y[:, valid].var(axis=0), kind="stable")
    return valid[order[:top_k]]
