#!/usr/bin/env python3
"""Recompute the Table 2 Ours Full means from the sealed patient scores."""

import argparse
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, log
from pathlib import Path

ASSET = Path(__file__).resolve().parents[1] / "assets" / "sealed_summary_verify.json"
SOURCE_SHA256 = "6957144b8ca1dd42ae081809fe91da597673ba9fdc39c00ad69a79780df14a1e"
PUBLIC_SHA256 = "48894ef9e442e6a18a4113072b7e0e2a3ff030389bf35c80932543620c3392fa"
DEFAULT = {"k": 6, "alpha": 0.45, "rank": 32}
SCHEMA = "dualnucst-paper-table2-patient-scores-v1"
PAPER = {
    "HER2ST": (7, ("0.1447", "0.1930", "1.7255")),
    "Alex": (6, ("0.0903", "0.1855", "0.2794")),
    "HEST-ccRCC": (24, ("0.1425", "0.2860", "0.4904")),
    "COLON MAP": (15, ("0.2292", "0.2931", "0.6698")),
}
FIELDS = ("pcc_m", "pcc_h", "mse_log10")
FACTOR = log(10.0) ** 2


def read_rows(path):
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    source = json.loads(payload)
    if source["default"] != DEFAULT or set(source["cohorts"]) != set(PAPER):
        raise ValueError("Unexpected default parameters or cohort set")
    if source.get("schema") == SCHEMA:
        if digest != PUBLIC_SHA256 or source["source_sha256"] != SOURCE_SHA256:
            raise ValueError("Public extract or its source hash differs from the freeze")
        return source["cohorts"], digest
    if digest != SOURCE_SHA256:
        raise ValueError("Input SHA256 differs from the archived sensitivity summary")
    cohorts = {}
    for cohort, record in source["cohorts"].items():
        check = record["default_check"]
        patients = check["default"]["patient_scores"]
        if not check["pass"] or set(patients) != set(record["folds"]):
            raise ValueError(f"{cohort}: default gate or fold coverage failed")
        rows = []
        for case, score in sorted(patients.items()):
            if not isclose(score["mse_log10"] * FACTOR, score["mse_ln"], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{cohort}: archived change-of-base mismatch")
            rows.append(dict(zip(FIELDS, (score[k] for k in FIELDS))))
        cohorts[cohort] = rows
    return cohorts, digest


def verify(cohorts):
    results = {}
    for cohort, (n, expected) in PAPER.items():
        rows = cohorts[cohort]
        if len(rows) != n or any(set(r) != set(FIELDS) for r in rows):
            raise ValueError(f"{cohort}: expected {n} patients and three fields per patient")
        for row in rows:
            if not all(isinstance(x, (int, float)) and isfinite(x) for x in row.values()):
                raise ValueError(f"{cohort}: nonnumeric or nonfinite patient score")
            if max(abs(row[k]) for k in FIELDS[:2]) > 1 or row["mse_log10"] < 0:
                raise ValueError(f"{cohort}: patient score outside valid range")
        pcc_m, pcc_h, mse_log10 = [fsum(r[k] for r in rows) / n for k in FIELDS]
        actual = tuple(f"{x:.4f}" for x in (pcc_m, pcc_h, mse_log10 * FACTOR))
        if actual != expected:
            raise ValueError(f"{cohort}: got {actual}, paper requires {expected}")
        results[cohort] = (n, actual, mse_log10)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ASSET, help="Original archive or bundled extract")
    parser.add_argument("--export-public", type=Path, help="Create an anonymized extract in a new file")
    args = parser.parse_args()
    try:
        cohorts, digest = read_rows(args.source)
        results = verify(cohorts)
        if args.export_public:
            if digest != SOURCE_SHA256:
                raise ValueError("Public export requires the original archived JSON")
            with args.export_public.open("x", encoding="utf-8", newline="\n") as stream:
                json.dump({"schema": SCHEMA, "source_sha256": SOURCE_SHA256, "default": DEFAULT,
                           "cohorts": cohorts}, stream, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"TABLE2_VERIFY FAIL {error}\n")
    for cohort, (n, (pcc_m, pcc_h, mse_ln), mse_log10) in results.items():
        print(f"PASS {cohort} n={n} PCC(M)={pcc_m} PCC(H)={pcc_h} "
              f"MSE_ln={mse_ln} mse_log10={mse_log10:.9f}")
    print(f"TABLE2_VERIFY PASS cohorts={len(results)} patients={sum(r[0] for r in results.values())} sha256={digest}")


if __name__ == "__main__":
    main()
