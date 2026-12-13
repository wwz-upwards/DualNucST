#!/usr/bin/env python3
"""CPU replay, optional prediction export, and patient-equal scoring."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dualnucst.inference import DEFAULT_FUSION_MODE, FUSION_MODES, fuse_predictions
from dualnucst.metrics import evaluate_slide, verify_fold_isolation


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def load_matrix(path, keys, *, expression=True, stage=None):
    with np.load(path, allow_pickle=False) as data:
        names = [key for key in keys if key in data]
        if not names:
            raise ValueError(f"{path}: missing one of {keys}")
        matrix = np.asarray(data[names[0]])
        axes = []
        for candidates in (("spot_ids",), ("genes", "gene_ids")):
            if not expression and axes:
                break
            values = [data[key] for key in candidates if key in data]
            if not values or any(v.ndim != 1 or v.dtype.kind not in "USiu" for v in values):
                raise ValueError(f"{path}: explicit ordered {candidates} axis required")
            axis = values[0].astype(str)
            if (len(set(axis)) != len(axis) or any(not x.strip() or x != x.strip() for x in axis)
                    or any(not np.array_equal(axis, v.astype(str)) for v in values[1:])):
                raise ValueError(f"{path}: invalid or conflicting {candidates} axes")
            axes.append(axis)
        embedded = str(data["stage"].item()) if "stage" in data else None
        already_graph = bool(data["already_bigraph"].item()) if "already_bigraph" in data else False
        if stage and ((embedded is not None and embedded != stage) or (already_graph and stage != "full")):
            raise ValueError(f"{path}: prediction metadata conflicts with {stage}")
    if matrix.ndim != 2 or not matrix.size or not np.isfinite(matrix).all():
        raise ValueError(f"{path}: invalid expression or coordinate matrix")
    if tuple(map(len, axes)) != matrix.shape[:len(axes)]:
        raise ValueError(f"{path}: matrix dimensions and axes differ")
    return matrix, axes


def check_axes(got, expected, path):
    if len(got) > len(expected) or any(not np.array_equal(a, b) for a, b in zip(got, expected)):
        raise ValueError(f"{path}: ordered axis mismatch")


def run(args):
    entries = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError("Expected a nonempty manifest list")
    root = args.manifest.resolve().parent
    labels_seen = set()
    cases = defaultdict(list)
    splits = {}
    export = []
    for index, row in enumerate(entries, 1):
        train, val, test = (row[k] for k in ("train_patients", "val_patients", "test_patients"))
        for ids in (train, val, test):
            if (not isinstance(ids, list) or not ids
                    or any(not isinstance(p, str) or not p.strip() or p != p.strip() for p in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("Invalid manifest patient list")
        verify_fold_isolation(train, val, test)
        patient = row["patient"]
        if test != [patient]:
            raise ValueError("Each entry must identify its single held-out patient")
        split = (frozenset(train), frozenset(val))
        if splits.setdefault(patient, split) != split:
            raise ValueError(f"Inconsistent split across slices of {patient}")
        label = (root / row["test_label"]).resolve()
        if label in labels_seen:
            raise ValueError(f"Duplicate test label {label}")
        labels_seen.add(label)
        truth, axes = load_matrix(label, ("y_target", "y_true", "y"))

        def prediction(field, stage):
            path = (root / row[field]).resolve()
            if path == label or file_sha256(path) == label_sha:
                raise ValueError(f"Prediction aliases test labels: {path}")
            pred, pred_axes = load_matrix(path, (stage, "y_pred"), stage=stage)
            check_axes(pred_axes, axes, path)
            return pred

        label_sha = file_sha256(label)
        stage = args.fusion_mode
        if "test_pred" in row:
            if row["pred_stage"] != stage:
                raise ValueError("pred_stage must match --fusion-mode for precomputed predictions")
            pred = prediction("test_pred", stage)
        else:
            direct = prediction("direct", "direct")
            retrieved = None if stage == "direct" else prediction("retrieval", "retrieval")
            xy = pool = None
            if stage == "full":
                coords_path = root / row["coords"]
                xy, coord_axes = load_matrix(coords_path, ("coords", "pixel_xy", "xy"), expression=False)
                check_axes(coord_axes, axes, coords_path)
                receipts = row["train_labels"]
                if {r["patient"] for r in receipts} != set(train):
                    raise ValueError("Training label receipts must cover exactly the training patients")
                used_sha = {label_sha}
                used_matrices = {sha256(truth.astype(np.float64).tobytes()).digest()}
                matrices = []
                for receipt in receipts:
                    path = (root / receipt["path"]).resolve()
                    actual = file_sha256(path)
                    if actual != receipt["sha256"] or actual in used_sha:
                        raise ValueError(f"Incorrect or aliased training label: {path}")
                    used_sha.add(actual)
                    matrix, train_axes = load_matrix(path, ("y_target", "y_true", "y"))
                    check_axes(train_axes[1:], axes[1:], path)
                    content = sha256(matrix.astype(np.float64).tobytes()).digest()
                    if content in used_matrices:
                        raise ValueError(f"Duplicate or held-out expression in training labels: {path}")
                    used_matrices.add(content)
                    matrices.append(matrix)
                pool = np.concatenate(matrices)
            pred = fuse_predictions(direct, retrieved, row.get("best_w"), fusion_mode=stage,
                                    coords=xy, y_train=pool)
        cases[patient].append(evaluate_slide(truth, pred))
        if args.prediction_dir is not None:
            export.append((index, pred, axes))

    fields = ("pcc_m", "pcc_h", "mse_ln", "mse_log10")
    patients = {
        patient: {"n_slides": len(scores),
                  **{k: float(np.mean([s[k] for s in scores])) for k in fields}}
        for patient, scores in sorted(cases.items())
    }
    means = {k: float(np.mean([p[k] for p in patients.values()])) for k in fields}
    if args.prediction_dir is not None:
        args.prediction_dir.mkdir(parents=True, exist_ok=False)
        for index, pred, axes in export:
            with (args.prediction_dir / f"{index:04d}.npz").open("xb") as stream:
                np.savez_compressed(stream, y_pred=pred, spot_ids=axes[0], genes=axes[1],
                                    stage=args.fusion_mode, already_bigraph=args.fusion_mode == "full")
    return {"fusion_mode": args.fusion_mode, "MSE": means["mse_ln"],
            "n_patients": len(patients), "n_slides": len(entries), **means, "patients": patients}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--fusion-mode", choices=FUSION_MODES, default=DEFAULT_FUSION_MODE)
    parser.add_argument("--prediction-dir", type=Path, help="Export predictions to a new directory")
    args = parser.parse_args()
    print(json.dumps(run(args), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
