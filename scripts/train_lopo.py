#!/usr/bin/env python3
"""Train DualNucST on checksummed, prepared patient-level LOPO folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dualnucst.inference import FUSION_MODES
from dualnucst.prepared import (
    ROLES, check_axes, check_splits, load_labels, read_asset, read_manifest, sha256, text_axis,
)


def make_visual_batch(sec, rows, im_mu, im_sd, c_mu, c_sd, device):
    import torch

    batch_size = len(rows)
    center = (sec["features"][rows] - im_mu) / im_sd
    valid = sec["ring_valid"][rows]
    ring = (sec["ring_features"][rows] - im_mu[:, None, :]) / im_sd[:, None, :]
    ring[~valid] = 0
    cells = np.zeros((batch_size, 96, 384), dtype=np.float32)
    cell_xy = np.zeros((batch_size, 96, 2), dtype=np.float32)
    cell_valid = np.zeros((batch_size, 96), dtype=bool)
    for index, row in enumerate(rows):
        start, stop = sec["cell_offsets"][row:row + 2]
        count = stop - start
        cells[index, :count] = (sec["cell_emb"][start:stop] - c_mu) / c_sd
        cell_xy[index, :count] = sec["cell_rxy"][start:stop] / 50.0
        cell_valid[index, :count] = True
    arrays = dict(center=center, ring=ring, ring_xy=sec["ring_rxy"][rows],
                  ring_valid=valid, cells=cells, cell_xy=cell_xy, cell_valid=cell_valid)
    return {key: torch.from_numpy(value).to(device) for key, value in arrays.items()}


def load_section(root, record, label, uni=False):
    def checked(ref):
        data = read_asset(root, ref)
        check_axes(root, ref, data, label)
        return data

    n = len(label["y"])
    ref = record["visual"]
    if uni:
        keys = ["neighbor_index", "ring_valid", "ring_rxy"]
        with np.load(root / ref["path"], allow_pickle=False) as archive:
            keys += [key for key in ("spot_ids", "pixel_xy", "coords") if key in archive.files]
        visual = read_asset(root, ref, keys)
        check_axes(root, ref, visual, label)
    else:
        visual = checked(ref)
    neighbor, valid, rxy = (visual[key] for key in ("neighbor_index", "ring_valid", "ring_rxy"))
    if (neighbor.ndim != 2 or not neighbor.shape[1] or len(neighbor) != n
            or neighbor.dtype.kind not in "iu" or neighbor.shape != valid.shape
            or not np.isin(valid, (0, 1)).all() or rxy.shape != (*valid.shape, 2)
            or not np.isfinite(rxy).all()):
        raise ValueError("Invalid frozen neighborhood arrays")
    mask = valid.astype(bool)
    if np.any(neighbor[mask] < 0) or np.any(neighbor[mask] >= n):
        raise ValueError("Frozen valid neighbor index out of range")
    if uni:
        uni_ref = record["uni"]
        source = read_asset(root, uni_ref)
        if "axes" in uni_ref:
            sidecar = read_asset(root, uni_ref["axes"])
            if "spot_ids" in source and not np.array_equal(source["spot_ids"], sidecar["spot_ids"]):
                raise ValueError("UNI embedded axis conflicts with sidecar")
            source["spot_ids"] = sidecar["spot_ids"]
        ids = text_axis(source, "spot_ids")
        position = {spot: i for i, spot in enumerate(ids)}
        if set(position) != set(label["spot_ids"]) or source["features"].shape != (n, 1024):
            raise ValueError("UNI cache must match the frozen spot set with 1024 features")
        center = source["features"][[position[spot] for spot in label["spot_ids"]]].astype(np.float32)
        ring = np.zeros((*mask.shape, 1024), dtype=np.float32)
        ring[mask] = center[neighbor[mask]]
    else:
        center = visual["center_features"]
        ring = visual["ring_features"]
    dim = 1024 if uni else 4608
    if center.shape != (n, dim) or ring.shape != (*mask.shape, dim):
        raise ValueError("Unexpected center or ring dimensions")
    cells = checked(record["nuclei"])
    offsets, emb, cell_xy = (cells[key] for key in ("cell_offsets", "cell_emb", "cell_rxy"))
    if (offsets.shape != (n + 1,) or offsets.dtype.kind not in "iu"
            or offsets[0] != 0 or offsets[-1] != len(emb)
            or not np.array_equal(offsets, np.sort(offsets)) or np.any(np.diff(offsets) > 96)
            or emb.shape != (len(emb), 384) or cell_xy.shape != (len(emb), 2)):
        raise ValueError("Invalid CellViT arrays or spot offsets")
    if not all(np.isfinite(x).all() for x in (center, ring, emb, cell_xy)):
        raise ValueError("Nonfinite visual/nucleus features")
    section = dict(label, y=label["y"].astype(np.float32), features=center.astype(np.float32),
                   ring_features=ring.astype(np.float32, copy=False), neighbor_index=neighbor,
                   ring_valid=mask, ring_rxy=rxy.astype(np.float32), cell_emb=emb.astype(np.float32),
                   cell_rxy=cell_xy.astype(np.float32), cell_offsets=offsets)
    geometry = {key: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
                for key, value in (("neighbor_index", neighbor), ("ring_valid", valid), ("ring_rxy", rxy))}
    return section, geometry


def run_fold(args, fold, root, cohort, labels, uni):
    from dualnucst.engine import train_and_eval_fold
    import torch

    name = fold["fold"]
    final = args.out_dir / name
    lock = args.out_dir / f".{name}.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"{name} is already locked: {lock}") from exc
    try:
        with os.fdopen(lock_fd, "w", encoding="utf-8") as stream:
            stream.write(str(os.getpid()))
        if final.exists():
            raise FileExistsError(f"Fold output exists: {final}")
        staging = Path(tempfile.mkdtemp(prefix=f".{name}-attempt-", dir=args.out_dir))
        sections, geometry = {}, {}
        for role in ROLES:
            for slide in fold[role]:
                sections[slide], geometry[slide] = load_section(root, cohort["slides"][slide], labels[slide], uni)
        train_and_eval_fold(fold, sections, make_visual_batch, staging, torch.device(args.device),
                               epochs=args.epochs, seed=42, fusion_mode=args.fusion_mode)
        stages = set(("DIRECT", "RETRIEVAL", args.fusion_mode.upper()))
        expected = {f"DualNucST_{stage}_{name}_seed42/predictions_best/{slide}.npz"
                    for stage in stages for slide in fold["test"]}
        expected.add(f"DualNucST_{args.fusion_mode.upper()}_{name}_seed42/history.json")
        for relative in sorted(expected):
            path = staging / relative
            if not path.is_file():
                raise FileNotFoundError(f"Expected fold artifact: {path}")
            if path.suffix == ".npz":
                with np.load(path, allow_pickle=False) as data:
                    truth = labels[path.stem]
                    if (not np.array_equal(text_axis(data, "spot_ids"), truth["spot_ids"])
                            or not np.array_equal(text_axis(data, "genes"), truth["genes"])
                            or data["y_pred"].shape != truth["y"].shape
                            or not np.isfinite(data["y_pred"]).all()):
                        raise ValueError(f"Invalid prediction {path}")
        config = Path(__file__).resolve().parents[1] / "configs" / "default_config.json"
        receipt = {"fold": fold, "seed": 42, "epochs": args.epochs, "fusion_mode": args.fusion_mode,
                   "image_dim": 1024 if uni else 4608, "frozen_graph_sha256": geometry,
                   "manifest_sha256": sha256(args.manifest), "config_sha256": sha256(config),
                   "files": {relative: sha256(staging / relative) for relative in sorted(expected)}}
        (staging / "accepted.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        os.replace(staging, final)
        print(f"COMMITTED {name} {final}", flush=True)
    finally:
        lock.unlink()


def main(*, uni=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    if not uni:
        parser.add_argument("--cohort", required=True)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu",
                        help="For CUDA, expose exactly one GPU with CUDA_VISIBLE_DEVICES.")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--fusion-mode", choices=FUSION_MODES, default="full" if uni else "linear")
    parser.add_argument("--dry-run", action="store_true", help="Validate all prepared assets without training.")
    args = parser.parse_args()
    if args.device == "cpu" or args.dry_run:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif len(os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.getenv("CUDA_VISIBLE_DEVICES"):
        parser.error("Set CUDA_VISIBLE_DEVICES to one GPU before running.")
    cohorts, root = read_manifest(args.manifest)
    cohort = cohorts["HEST-ccRCC" if uni else args.cohort]
    check_splits(cohort)
    labels = load_labels(root, cohort)
    end = len(cohort["folds"]) if args.end is None else args.end
    if not 0 <= args.start < end <= len(cohort["folds"]):
        parser.error("--start and --end must select a nonempty zero-based fold interval")
    if args.dry_run:
        for slide, record in cohort["slides"].items():
            _, geometry = load_section(root, record, labels[slide], uni)
            print(f"INPUT PASS {slide} neighbor_sha256={geometry['neighbor_index']}")
        return
    if args.out_dir is None:
        parser.error("--out-dir is required for training")
    if args.epochs <= 6:
        parser.error("The frozen schedule requires at least seven epochs")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fold in cohort["folds"][args.start:end]:
        run_fold(args, fold, root, cohort, labels, uni)


if __name__ == "__main__":
    main()
