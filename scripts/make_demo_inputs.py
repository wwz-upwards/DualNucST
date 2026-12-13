#!/usr/bin/env python3
"""Generate synthetic six-model replay inputs without downloading any data."""

import argparse
import json
from pathlib import Path

import numpy as np

from sealed_4cohort_loader import COHORTS, METRICS, MODEL_ORDER
from dualnucst.bigraph import apply_bigraph
from dualnucst.metrics import evaluate_slide
from dualnucst.prepared import SCALE, sha256


def generate(root, include_features):
    root.mkdir(parents=True, exist_ok=False)
    assets = root / "sample_data"
    assets.mkdir()
    rng = np.random.default_rng(42)
    genes = np.array(["IGKC", "COL1A2", "SPP1", "TPM2"] + [f"GENE{i:02d}" for i in range(60)])
    xy = np.stack(np.meshgrid(np.arange(7), np.arange(7)), axis=-1).reshape(-1, 2) * 100.0
    spot_ids = np.array([f"SPOT{i:02d}" for i in range(len(xy))])
    x, y = (xy / xy.max()).T
    structure = np.column_stack((x, y, np.sin(x * 6), np.cos(y * 6), ((x + y) > .8).astype(float)))
    axes = dict(spot_ids=spot_ids, genes=genes, pixel_xy=xy)

    def dump(name, **arrays):
        path = assets / f"{name}.npz"
        np.savez_compressed(path, **arrays)
        return {"path": path.relative_to(root).as_posix(), "sha256": sha256(path)}

    manifest = {"scale": SCALE, "cohorts": {}}
    for ci, cohort in enumerate(COHORTS):
        slides = [f"S{i + 1}" for i in range(3)]
        labels = {
            slide: np.maximum(.02, 1.8 + structure @ rng.normal(0, .38, (5, len(genes)))
                              + rng.normal(0, .15, (len(xy), len(genes)))).astype(np.float32)
            for slide in slides
        }
        section, folds = {}, []
        scores = {model: [] for model in MODEL_ORDER}
        for i, slide in enumerate(slides):
            val, train = slides[(i + 1) % 3], slides[(i + 2) % 3]
            folds.append(dict(fold=f"F{i + 1}", train=[train], val=[val], test=[slide]))
            prefix = f"{ci}_{slide}"
            truth = labels[slide]
            record = {"donor": f"PATIENT{i + 1}", "label": dump(prefix + "_label", y_target=truth, **axes),
                      "predictions": {}}
            direct = np.maximum(0, truth + rng.normal(0, .08, truth.shape))
            ret = np.maximum(0, truth + rng.normal(0, .12, truth.shape))
            full = apply_bigraph(.6 * direct + .4 * ret, xy, labels[train])
            record["predictions"]["Ours"] = {
                "direct": dump(prefix + "_direct", y_pred=direct, **axes),
                "retrieval": dump(prefix + "_retrieval", y_pred=ret, **axes),
                "direct_weight": .6, "weight_split": "val",
            }
            scores["Ours"].append(evaluate_slide(truth, full))
            for j, model in enumerate(MODEL_ORDER[1:]):
                pred = np.maximum(0, truth + rng.normal(0, .20 + .07 * j, truth.shape))
                record["predictions"][model] = dump(prefix + "_" + model, y_pred=pred, **axes)
                scores[model].append(evaluate_slide(truth, pred))
            if include_features and cohort == "HEST-ccRCC":
                distance = np.sum((xy[:, None] - xy[None, :]) ** 2, axis=-1)
                np.fill_diagonal(distance, np.inf)
                neighbors = np.argsort(distance, axis=1, kind="stable")[:, :20]
                center = rng.standard_normal((len(xy), 4608), dtype=np.float32)
                record["visual"] = dump(prefix + "_visual", center_features=center,
                    ring_features=center[neighbors].astype(np.float16), neighbor_index=neighbors,
                    ring_valid=np.ones_like(neighbors, dtype=bool),
                    ring_rxy=((xy[neighbors] - xy[:, None]) / 600).astype(np.float32), **axes)
                order = rng.permutation(len(xy))
                record["uni"] = dump(prefix + "_uni", spot_ids=spot_ids[order],
                    features=rng.standard_normal((len(xy), 1024), dtype=np.float32)[order])
                record["nuclei"] = dump(prefix + "_nuclei", cell_offsets=2 * np.arange(len(xy) + 1),
                    cell_emb=rng.standard_normal((2 * len(xy), 384), dtype=np.float32),
                    cell_rxy=rng.standard_normal((2 * len(xy), 2), dtype=np.float32), **axes)
            section[slide] = record
        table2 = {model: {key: float(np.mean([row[key] for row in rows])) for key in METRICS}
                  for model, rows in scores.items()}
        manifest["cohorts"][cohort] = dict(slides=section, folds=folds, table2=table2)
    (root / "cohorts.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cohort = manifest["cohorts"]["HER2ST"]
    record = cohort["slides"]["S1"]
    replay = record["predictions"]["Ours"]
    coord = dump("eval_coords", spot_ids=spot_ids, coords=xy)
    train = cohort["slides"]["S3"]["label"]
    eval_manifest = [dict(patient="PATIENT1", train_patients=["PATIENT3"], val_patients=["PATIENT2"],
                          test_patients=["PATIENT1"], test_label=record["label"]["path"],
                          direct=replay["direct"]["path"], retrieval=replay["retrieval"]["path"],
                          best_w=.6, coords=coord["path"], train_labels=[dict(train, patient="PATIENT3")])]
    (root / "eval.json").write_text(json.dumps(eval_manifest, indent=2), encoding="utf-8")
    print(f"SYNTHETIC INPUTS {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--with-features", action="store_true", help="Also generate synthetic ccRCC training caches.")
    args = parser.parse_args()
    generate(args.out_dir, args.with_features)
