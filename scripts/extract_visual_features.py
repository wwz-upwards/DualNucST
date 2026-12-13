#!/usr/bin/env python3
"""Encode registered RGB patches using an externally supplied TorchScript encoder."""

import argparse
import os
import sys
from pathlib import Path

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dualnucst.macenko import apply_macenko, fit_macenko


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patches", type=Path, required=True,
                        help="NPZ with rgb (N,H,W,3 uint8), spot_ids, neighbor_index, ring_valid and ring_rxy")
    parser.add_argument("--encoder", type=Path, required=True,
                        help="TorchScript module including the model-specific preprocessing, with NCHW uint8 input")
    parser.add_argument("--dimension", type=int, choices=(1024, 4608), required=True)
    parser.add_argument("--reference-rgb", type=Path, help="Optional fixed Macenko reference as a uint8 RGB NPY")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    torch.set_num_threads(1)
    encoder = torch.jit.load(str(args.encoder), map_location="cpu").eval()
    target = None if args.reference_rgb is None else fit_macenko(np.load(args.reference_rgb, allow_pickle=False))[:2]
    with np.load(args.patches, allow_pickle=False) as source:
        rgb = source["rgb"]
        spot_ids, neighbors, valid, xy = [source[k] for k in
                                          ("spot_ids", "neighbor_index", "ring_valid", "ring_rxy")]
    if (rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3 or len(rgb) == 0
            or spot_ids.shape != (len(rgb),) or len(set(spot_ids)) != len(rgb)
            or neighbors.ndim != 2 or neighbors.shape[0] != len(rgb) or valid.shape != neighbors.shape
            or xy.shape != (*neighbors.shape, 2) or not np.issubdtype(neighbors.dtype, np.integer)
            or valid.dtype != bool or not np.isfinite(xy).all()
            or np.any(neighbors[valid] < 0) or np.any(neighbors[valid] >= len(rgb))):
        raise ValueError("Invalid patch IDs, RGB shape, or registered neighbor arrays")

    embeddings = []
    fallbacks = 0
    with torch.inference_mode():
        for start in range(0, len(rgb), args.batch_size):
            patches = rgb[start:start+args.batch_size]
            if target is not None:
                normalized = [apply_macenko(p, *target) for p in patches]
                fallbacks += sum(item[1] for item in normalized)
                patches = np.stack([item[0] for item in normalized])
            out = encoder(torch.from_numpy(patches).permute(0, 3, 1, 2)).float().cpu().numpy()
            if out.shape != (len(patches), args.dimension) or not np.isfinite(out).all():
                raise ValueError("Encoder returned invalid features or a different embedding dimension")
            embeddings.append(out)
    features = np.concatenate(embeddings, axis=0)
    safe_neighbors = np.where(valid, neighbors, 0)
    with args.output.open("xb") as stream:
        if args.dimension == 1024:
            np.savez_compressed(stream, features=features, spot_ids=spot_ids)
        else:
            np.savez_compressed(stream, center_features=features, spot_ids=spot_ids,
                                ring_features=np.where(valid[..., None], features[safe_neighbors], 0),
                                neighbor_index=neighbors, ring_valid=valid, ring_rxy=xy)
    print(f"Encoded {len(features)} spots at width {args.dimension}. Macenko fallbacks {fallbacks}.")


if __name__ == "__main__":
    main()
