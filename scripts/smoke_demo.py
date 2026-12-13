#!/usr/bin/env python3
"""Run a deterministic CPU smoke test with synthetic histology features."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dualnucst import evaluate_slide, verify_fold_isolation
from dualnucst.engine import build_model
from dualnucst.inference import fuse_predictions
from dualnucst.retrieval import build_reference_keys, retrieve_expression


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional path for a new metrics JSON")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)

    verify_fold_isolation(["train"], ["validation"], ["test"])
    with np.load(ROOT / "demo" / "synthetic_fixture.npz", allow_pickle=False) as fixture:
        visual = {key: torch.from_numpy(fixture[key]) for key in
                  ("center", "ring", "ring_xy", "ring_valid", "cells", "cell_xy", "cell_valid")}
        truth, train, coords = [fixture[key] for key in ("truth", "train", "coords")]
    model, _ = build_model(truth.shape[1], seed=42, img_dim=visual["center"].shape[1])
    model.eval()
    with torch.inference_mode():
        model._macro_mean = visual["center"].mean(0, keepdim=True)
        result = model(visual)
        residual = model._last_dy
        direct = (model._last_ybase + model.alpha * (residual - residual.mean(0))).numpy()
        queries = F.normalize(result["z_r"], dim=-1).numpy()
    keys = build_reference_keys(model.retrieval_anchor, train, torch.device("cpu"))
    retrieved = retrieve_expression(queries, keys, train)
    refined = fuse_predictions(direct, retrieved, 0.65, fusion_mode="full", coords=coords, y_train=train)
    report = {
        "fixture": "synthetic",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": str(next(model.parameters()).device),
        "spots": len(coords),
        "genes": truth.shape[1],
        "training_reference_spots": len(train),
        "direct": evaluate_slide(truth, direct),
        "full": evaluate_slide(truth, refined),
    }
    if not np.isfinite([*report["direct"].values(), *report["full"].values()]).all():
        raise ValueError("The demo produced nonfinite metrics")
    if np.allclose(refined, direct):
        raise ValueError("The full pipeline did not change the direct prediction")
    output = json.dumps(report, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as target:
            target.write(output + "\n")
    print(output)
    print("SMOKE_DEMO_PASS")


if __name__ == "__main__":
    main()
