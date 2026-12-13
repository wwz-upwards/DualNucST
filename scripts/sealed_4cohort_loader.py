#!/usr/bin/env python3
"""Load a frozen, explicitly versioned set of four-cohort predictions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dualnucst.bigraph import apply_bigraph_with_basis, fit_bigraph_basis
from dualnucst.inference import fuse_predictions
from dualnucst.metrics import evaluate_slide as eval_table2_slide, pearson_per_gene as gene_pcc_vector
from dualnucst.prepared import check_axes, check_splits, load_labels, read_asset, read_manifest

COHORTS = ("HER2ST", "Alex", "HEST-ccRCC", "COLON MAP")
MODEL_ORDER = ("Ours", "STFlow", "TRIPLEX", "mclSTExp", "BLEEP", "HisCMCL")
METRICS = ("pcc_m", "pcc_h", "mse_ln")
PAPER_AXES = {"HER2ST": (7, 32, 785), "Alex": (6, 6, 685),
              "HEST-ccRCC": (24, 24, 654), "COLON MAP": (15, 27, 785)}


def prediction(root, ref, label):
    values = read_asset(root, ref)
    check_axes(root, ref, values, label, genes=True)
    matrix = np.asarray(values[ref.get("key", "y_pred")], dtype=np.float64)
    if matrix.shape != label["y"].shape or not np.isfinite(matrix).all():
        raise ValueError(f"{ref['path']}: invalid expression")
    return matrix


def load_sealed_cohort(cohort, manifest, *, target_slides=None, verify_table2_gate=True):
    cohorts, root = read_manifest(manifest)
    config = cohorts[cohort]
    check_splits(config)
    labels = load_labels(root, config)
    expected = config.get("table2")
    if verify_table2_gate and expected is None:
        paper_reference = Path(__file__).resolve().parents[1] / "assets" / "table2_reference.json"
        expected = json.loads(paper_reference.read_text(encoding="utf-8"))[cohort]
        dimensions = (len(config["folds"]), len(labels), len(next(iter(labels.values()))["genes"]))
        if dimensions != PAPER_AXES[cohort]:
            raise ValueError(f"{cohort}: expected frozen benchmark dimensions {PAPER_AXES[cohort]}")
    if verify_table2_gate and set(expected) != set(MODEL_ORDER):
        raise ValueError(f"{cohort}: missing frozen Table 2 scores for all six methods")
    keys = list(labels)
    wanted = keys if target_slides is None else list(target_slides)
    if not wanted or len(wanted) != len(set(wanted)) or not set(wanted).issubset(labels):
        raise ValueError(f"{cohort}: invalid requested slides")
    splits, slide_to_fold = {}, {}
    preds = {model: {} for model in MODEL_ORDER}
    provenance = {model: {} for model in MODEL_ORDER}
    per_fold = {model: [] for model in MODEL_ORDER}
    for fold in config["folds"]:
        name = fold["fold"]
        train, val, test = (fold[key] for key in ("train", "val", "test"))
        splits[name] = (train, val, test)
        slide_to_fold.update({slide: name for slide in test})
        basis = None
        for slide in test:
            label, record = labels[slide], config["slides"][slide]
            refs = record["predictions"]
            if set(refs) != set(MODEL_ORDER):
                raise ValueError(f"{slide}: expected six frozen prediction records")
            for model, ref in refs.items():
                if model == "Ours" and "direct" in ref:
                    if ref.get("weight_split") != "val":
                        raise ValueError(f"{slide}: frozen w requires validation provenance")
                    if basis is None:
                        basis = fit_bigraph_basis(np.concatenate([labels[s]["y"] for s in train]))
                    direct = prediction(root, ref["direct"], label)
                    retrieval = prediction(root, ref["retrieval"], label)
                    matrix = apply_bigraph_with_basis(
                        fuse_predictions(direct, retrieval, ref["direct_weight"]), label["coords"], basis
                    )
                else:
                    if model == "Ours" and ref.get("stage") != "full":
                        raise ValueError(f"{slide}: Ours requires the frozen linear fusion with Bi-Graph stage")
                    matrix = prediction(root, ref, label)
                preds[model][slide] = matrix
                provenance[model][slide] = ref
        for model in MODEL_ORDER:
            per_fold[model].append([eval_table2_slide(labels[s]["y"], preds[model][s]) for s in test])
    scores = {}
    for model in MODEL_ORDER:
        row = {key: float(np.mean([np.mean([s[key] for s in rows]) for rows in per_fold[model]]))
               for key in METRICS}
        if verify_table2_gate:
            reference = expected[model]
            if not all(np.isfinite(float(reference[key])) for key in METRICS):
                raise ValueError(f"{model}: nonfinite frozen Table 2 score")
            row["max_delta"] = max(abs(row[key] - float(reference[key])) for key in METRICS)
            if row["max_delta"] >= 1e-4:
                raise ValueError(f"{cohort} {model}: Table 2 maximum deviation {row['max_delta']:.6g}")
        scores[model] = row
    return {
        "cohort": cohort, "folds": list(splits), "splits": splits,
        "slides": wanted, "slide_to_fold": slide_to_fold, "genes": labels[keys[0]]["genes"].tolist(),
        "gt_y": {s: label["y"] for s, label in labels.items()},
        "gt_xy": {s: label["coords"] for s, label in labels.items()},
        "preds": {m: {s: preds[m][s] for s in wanted} for m in MODEL_ORDER},
        "provenance": provenance, "table2_check": scores,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cohort", required=True, choices=COHORTS)
    args = parser.parse_args()
    print(load_sealed_cohort(args.cohort, args.manifest)["table2_check"])
