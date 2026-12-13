"""Training-constrained Bi-Graph refinement with the frozen paper settings."""

import numpy as np
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import spsolve

K = 6
ALPHA_PPR = 0.45
RANK = 32


def _geometry(y, coords, alpha, k):
    y = np.asarray(y, dtype=np.float64)
    xy = np.asarray(coords, dtype=np.float64)
    if y.ndim != 2 or not y.size or xy.shape != (len(y), 2):
        raise ValueError("Expected one (x, y) coordinate per prediction row")
    if not np.isfinite(y).all() or not np.isfinite(xy).all():
        raise ValueError("Nonfinite spatial coordinates or expression")
    if k < 1 or not 0 <= alpha < 1:
        raise ValueError("Require k >= 1 and 0 <= alpha < 1")
    return y, xy


def _spatial_weights(coords, k):
    n = len(coords)
    k = min(k, n - 1)
    neighbors = np.empty((n, k), dtype=np.intp)
    distances = np.empty((n, k), dtype=np.float64)
    for start in range(0, n, 128):
        block = cdist(coords[start:start + 128], coords, "sqeuclidean")
        rows = np.arange(len(block))
        block[rows, start + rows] = np.inf
        idx = np.argsort(block, axis=1, kind="stable")[:, :k]
        neighbors[start:start + len(block)] = idx
        distances[start:start + len(block)] = np.sqrt(np.take_along_axis(block, idx, axis=1))
    sigma = max(float(np.median(distances)), 1e-6)
    weights = sparse.csr_matrix(
        (np.exp(-0.5 * (distances.ravel() / sigma) ** 2),
         (np.repeat(np.arange(n), k), neighbors.ravel())),
        shape=(n, n),
    )
    weights = (weights + weights.T) * 0.5
    degree = np.asarray(weights.sum(axis=1)).ravel()
    return (sparse.diags(1 / np.maximum(degree, 1e-12)) @ weights).tocsr()


def ppr_exact(Y: np.ndarray, coords: np.ndarray, alpha: float = ALPHA_PPR, k: int = K):
    """Solve spatial PPR to convergence for numerical cross-checks."""
    y, xy = _geometry(Y, coords, alpha, k)
    if len(y) < 2 or alpha == 0:
        return y.copy()
    lhs = sparse.eye(len(y), format="csc") - alpha * _spatial_weights(xy, k).tocsc()
    return np.asarray(spsolve(lhs, (1.0 - alpha) * y)).reshape(y.shape)


def fit_bigraph_basis(y_train, rank=RANK):
    """Fit the gene basis from the current fold's training labels."""
    train = np.asarray(y_train, dtype=np.float64)
    if train.ndim != 2 or len(train) < 2 or not train.shape[1]:
        raise ValueError("Require at least two training expression rows")
    if rank < 1 or not np.isfinite(train).all():
        raise ValueError("Require a positive rank and finite training expression")
    centered = train - train.mean(axis=0, keepdims=True)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    return vectors[:, -min(rank, train.shape[1]):]


def apply_bigraph_with_basis(y_pred, coords, basis, k=K, alpha_ppr=ALPHA_PPR):
    """Replay the frozen exact PPR and equally weighted gene projection."""
    spatial = ppr_exact(y_pred, coords, alpha_ppr, k)
    if basis.ndim != 2 or basis.shape[0] != spatial.shape[1]:
        raise ValueError("Training gene basis must match the prediction gene axis")
    mean = spatial.mean(axis=0, keepdims=True)
    centered = spatial - mean
    return np.maximum(0.0, mean + 0.5 * centered + 0.5 * ((centered @ basis) @ basis.T))


def apply_bigraph(y_pred, coords, y_train, k=K, alpha_ppr=ALPHA_PPR, rank=RANK):
    return apply_bigraph_with_basis(y_pred, coords, fit_bigraph_basis(y_train, rank), k, alpha_ppr)
