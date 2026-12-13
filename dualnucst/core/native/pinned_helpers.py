"""Pinned FPS, augmentation and feature-contract helpers; torch is imported lazily."""
import numpy as np
from data_io import require

def finite(array,name):
    require(np.isfinite(array).all(),"Nonfinite "+name)

def farthest_point_indices(xy, limit=96):
    """Seed-free coverage selection; coordinate ordering breaks distance ties."""
    xy = np.asarray(xy, dtype=np.float64)
    require(xy.ndim == 2 and xy.shape[1] == 2, "Invalid nucleus coordinates")
    require(limit > 0, "max_cells must be positive")
    finite(xy, "nucleus coordinates")
    n = len(xy)
    if n <= limit:
        return np.arange(n, dtype=np.int64)
    # Canonical coordinate ordering avoids selecting early cache rows preferentially.
    order = np.lexsort((np.arange(n), xy[:, 1], xy[:, 0]))
    ordered = xy[order]
    centroid = ordered.mean(axis=0)
    first = int(np.argmin(np.sum((ordered - centroid) ** 2, axis=1)))
    chosen = np.empty(limit, dtype=np.int64)
    chosen[0] = first
    distance = np.sum((ordered - ordered[first]) ** 2, axis=1)
    distance[first] = -1
    for i in range(1, limit):
        next_index = int(np.argmax(distance))
        chosen[i] = next_index
        distance = np.minimum(distance, np.sum((ordered - ordered[next_index]) ** 2, axis=1))
        distance[chosen[:i + 1]] = -1
    return order[chosen]

def validate_cache(values, lane, record, signature, image_sha):
    n=record['spots']
    if str(np.asarray(values['signature']).item())!=signature or str(np.asarray(values['image_sha256']).item())!=image_sha:
        raise ValueError('Existing cache provenance mismatch: '+record['slide'])
    if np.asarray(values['spot_ids']).tolist()!=record['spot_ids']:
        raise ValueError('Cache must retain original geometry order and zero-RNA context nodes')
    if lane=='genbio':
        center=np.asarray(values['center_features']); ring=np.asarray(values['ring_features']); valid=np.asarray(values['ring_valid'])
        if center.shape!=(n,4608) or ring.shape!=(n,6,4608) or valid.shape!=(n,6) or valid.dtype.kind!='b':
            raise ValueError('Invalid image cache shape/mask')
        if not np.isfinite(center).all() or not np.isfinite(ring).all() or np.any(ring[~valid]!=0):
            raise ValueError('Nonfinite features or nonzero padded slots')
        if np.any(np.linalg.norm(center,axis=1)<=0) or np.any(np.linalg.norm(ring[valid],axis=1)<=0):
            raise ValueError('Degenerate valid image embeddings')
        if np.asarray(values['ring_relative_xy_um']).shape!=(n,6,2):raise ValueError('Invalid ring coordinate shape')
    elif lane=='cellvit':
        offsets=np.asarray(values['offsets']); embedding=np.asarray(values['embedding']); xy=np.asarray(values['relative_xy_um'])
        if offsets.dtype.kind not in 'iu' or offsets.shape!=(n+1,) or offsets[0]!=0 or np.any(np.diff(offsets)<0):
            raise ValueError('Invalid ragged nucleus offsets')
        total=int(offsets[-1])
        if embedding.shape!=(total,384) or xy.shape!=(total,2):raise ValueError('Invalid nuclear feature shape')
        for name,shape in [('morphology',(total,6)),('cell_type',(total,)),('type_probability',(total,)),
                           ('rgb_mean',(total,3)),('rgb_std',(total,3))]:
            if np.asarray(values[name]).shape!=shape:raise ValueError('Invalid nucleus field: '+name)
        for name in ('embedding','relative_xy_um','morphology','type_probability','rgb_mean','rgb_std'):
            if not np.isfinite(values[name]).all():raise ValueError('Nonfinite nucleus field: '+name)
        if len(xy) and np.max(np.linalg.norm(xy,axis=1))>50.0001:raise ValueError('Nuclei outside 100um capture')
    else:raise ValueError('Unknown lane')

def augment_features(visual):
    import torch
    """Training-only cached-token dropout; no pixel/stain augmentation is claimed."""
    augmented = dict(visual)
    cell_valid = visual["cell_valid"] & (torch.rand_like(visual["cell_valid"], dtype=torch.float32) >= 0.05)
    keep_nucleus_modality = torch.rand((cell_valid.shape[0], 1), device=cell_valid.device) >= 0.10
    augmented["cell_valid"] = cell_valid & keep_nucleus_modality
    ring_valid = visual["ring_valid"]
    draws = torch.rand_like(ring_valid, dtype=torch.float32)
    retained = ring_valid & (draws >= 0.10)
    # Keep at least three neighbors when available, retaining every neighbor if <3.
    for row in range(len(retained)):
        available = torch.nonzero(ring_valid[row], as_tuple=False).flatten()
        minimum = min(3, len(available))
        if int(retained[row].sum()) < minimum:
            selected = available[torch.argsort(draws[row, available], descending=True)[:minimum]]
            retained[row, selected] = True
    augmented["ring_valid"] = retained
    return augmented
