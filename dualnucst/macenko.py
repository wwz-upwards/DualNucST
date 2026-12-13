"""Fixed-reference Macenko normalization for RGB histology arrays."""

import numpy as np


def fit_macenko(rgb, beta=0.15, alpha=1.0):
    pixels = np.asarray(rgb, dtype=np.float64).reshape(-1, 3)
    od = -np.log((pixels + 1.0) / 255.0)
    tissue = od[np.all(od > beta, axis=1)]
    if len(tissue) < 500:
        raise ValueError("too few optical-density tissue pixels")
    covariance = np.cov(tissue, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    basis = eigenvectors[:, np.argsort(eigenvalues)[-2:]]
    projected = tissue @ basis
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    low, high = np.percentile(angles, [alpha, 100.0 - alpha])
    v_low = basis @ np.asarray([np.cos(low), np.sin(low)])
    v_high = basis @ np.asarray([np.cos(high), np.sin(high)])
    stain = np.column_stack([v_low, v_high]) if v_low[0] > v_high[0] else np.column_stack([v_high, v_low])
    concentration = np.linalg.lstsq(stain, od.T, rcond=None)[0]
    maximum = np.percentile(concentration, 99.0, axis=1)
    if not np.isfinite(stain).all() or not np.isfinite(maximum).all() or np.any(maximum <= 1e-6):
        raise ValueError("invalid Macenko stain estimate")
    return stain, maximum, int(len(tissue))


def apply_macenko(rgb, target_stain, target_maximum):
    shape = np.asarray(rgb).shape
    try:
        source_stain, source_maximum, tissue_pixels = fit_macenko(rgb)
    except (ValueError, np.linalg.LinAlgError):
        return np.asarray(rgb, dtype=np.uint8).copy(), True, 0
    pixels = np.asarray(rgb, dtype=np.float64).reshape(-1, 3)
    od = -np.log((pixels + 1.0) / 255.0)
    concentration = np.linalg.lstsq(source_stain, od.T, rcond=None)[0]
    concentration *= (np.asarray(target_maximum) / source_maximum)[:, None]
    normalized = 255.0 * np.exp(-np.asarray(target_stain) @ concentration)
    normalized = np.clip(normalized.T.reshape(shape), 0, 255).astype(np.uint8)
    return normalized, False, tissue_pixels
