"""Portable, checksummed prepared assets and patient-level LOPO splits."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .metrics import verify_fold_isolation

ROLES = ("train", "val", "test")
SCALE = "log10(1 + CP10K)"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("scale") != SCALE:
        raise ValueError(f"Manifest scale must be {SCALE!r}")
    return data["cohorts"], path.resolve().parent


def read_asset(root, ref, keys=None):
    path = root / ref["path"]
    if not re.fullmatch(r"[a-f0-9]{64}", ref["sha256"]) or sha256(path) != ref["sha256"]:
        raise ValueError(f"SHA256 mismatch for {ref['path']}")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in (data.files if keys is None else keys)}


def check_splits(cohort):
    slides = cohort["slides"]
    folds = cohort["folds"]
    if not slides or not folds:
        raise ValueError("A cohort must register both slides and folds")
    for name in (*slides, *(fold["fold"] for fold in folds)):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError(f"Invalid slide or fold identifier: {name!r}")
    donors = {row["donor"] for row in slides.values()}
    if not all(isinstance(donor, str) and donor.strip() for donor in donors):
        raise ValueError("Each slide requires a donor identifier")
    fold_ids, held_out = set(), {}
    for fold in folds:
        name = fold["fold"]
        roles = [fold[role] for role in ROLES]
        all_slides = [slide for role in roles for slide in role]
        if (name in fold_ids or not all(roles) or len(all_slides) != len(slides)
                or set(all_slides) != set(slides)):
            raise ValueError(f"{name}: split must cover each registered slide exactly once")
        by_role = [{slides[slide]["donor"] for slide in role} for role in roles]
        verify_fold_isolation(*by_role)
        if len(by_role[2]) != 1:
            raise ValueError(f"{name}: LOPO requires one test donor")
        test_donor = next(iter(by_role[2]))
        if test_donor in held_out:
            raise ValueError(f"Repeated test donor {test_donor}")
        held_out[test_donor] = name
        fold_ids.add(name)
    if set(held_out) != donors:
        raise ValueError("LOPO must test each registered donor")


def text_axis(data, *keys):
    arrays = [np.asarray(data[key]) for key in keys if key in data]
    if not arrays or any(a.ndim != 1 or a.dtype.kind not in ("U", "S") for a in arrays):
        raise ValueError(f"Expected string axis {keys}")
    axis = arrays[0].astype(str)
    if (not len(axis) or len(set(axis)) != len(axis) or not np.all(np.char.str_len(axis))
            or any(not np.array_equal(axis, a.astype(str)) for a in arrays[1:])):
        raise ValueError(f"Invalid, duplicate or conflicting axis {keys}")
    return axis


def load_labels(root, cohort):
    labels = {}
    expected_genes = None
    for slide, record in cohort["slides"].items():
        data = read_asset(root, record["label"])
        spots = text_axis(data, "spot_ids")
        genes = text_axis(data, "genes", "gene_ids")
        xy = np.asarray(data["pixel_xy"], dtype=np.float64)
        y = data["y_target"]
        if (y.shape != (len(spots), len(genes)) or xy.shape != (len(spots), 2)
                or not np.isfinite(y).all() or not np.isfinite(xy).all() or np.any(y < 0)):
            raise ValueError(f"{slide}: invalid target or XY")
        if expected_genes is not None and not np.array_equal(genes, expected_genes):
            raise ValueError(f"{slide}: cohort gene order changed")
        labels[slide] = {"y": y, "coords": xy, "spot_ids": spots, "genes": genes}
        expected_genes = genes
    return labels


def check_axes(root, ref, data, label, *, genes=False, coords=False):
    axes = dict(data)
    if "axes" in ref:
        sidecar = read_asset(root, ref["axes"])
        for key, value in sidecar.items():
            if key in axes and not np.array_equal(axes[key], value):
                raise ValueError(f"{ref['path']}: embedded axis conflicts with sidecar")
            axes[key] = value
    if not np.array_equal(text_axis(axes, "spot_ids"), label["spot_ids"]):
        raise ValueError(f"{ref['path']}: spot order mismatch")
    if genes and not np.array_equal(text_axis(axes, "genes", "gene_ids"), label["genes"]):
        raise ValueError(f"{ref['path']}: gene order mismatch")
    for key in ("pixel_xy", "coords"):
        if key in axes and not np.array_equal(axes[key], label["coords"]):
            raise ValueError(f"{ref['path']}: coordinate order or values mismatch")
    if coords and not any(key in axes for key in ("pixel_xy", "coords")):
        raise ValueError(f"{ref['path']}: missing XY coordinates")
    return axes
