"""Replay the paper's prediction stages from Direct and Retrieval arrays."""

import numpy as np

from .bigraph import apply_bigraph

DEFAULT_FUSION_MODE = "linear"
FUSION_MODES = ("direct", DEFAULT_FUSION_MODE, "mean_aligned", "full")


def fuse_predictions(direct, retrieval=None, weight=None, *, fusion_mode=DEFAULT_FUSION_MODE,
                     coords=None, y_train=None):
    if fusion_mode not in FUSION_MODES:
        raise ValueError(f"Unknown fusion mode: {fusion_mode}")
    direct = np.asarray(direct)
    if direct.ndim != 2 or not direct.size or not np.isfinite(direct).all():
        raise ValueError("Invalid Direct expression matrix")
    if fusion_mode == "direct":
        return direct.copy()
    retrieved = np.asarray(retrieval)
    if retrieved.shape != direct.shape or not np.isfinite(retrieved).all():
        raise ValueError("Retrieval must be finite and match the Direct matrix")
    if weight is None or not 0.0 <= weight <= 1.0:
        raise ValueError("A frozen validation weight in [0, 1] is required")
    if fusion_mode == "mean_aligned":
        # The historical path centered the original precision arrays before mixing.
        retrieved = retrieved - retrieved.mean(axis=0) + direct.mean(axis=0)
        return weight * direct + (1.0 - weight) * retrieved
    fused = weight * direct.astype(np.float64) + (1.0 - weight) * retrieved.astype(np.float64)
    if fusion_mode == "full":
        if coords is None or y_train is None:
            raise ValueError("Full requires test coordinates and training-only expression")
        return apply_bigraph(fused, coords, y_train)
    return fused
