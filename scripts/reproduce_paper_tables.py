#!/usr/bin/env python3
"""Recompute paper tables from bundled patient scores without external assets."""

import argparse
import math
import json
from pathlib import Path
from statistics import fmean

from export_sealed_tables import (
    COHORTS, METRICS, MODELS, bootstrap_ci, holm, load_patient_table, read_csv,
    wilcoxon_exact, write_csv,
)

ROOT = Path(__file__).resolve().parents[1]


def paired(cohort, comparison, metric, groups):
    """Use cohort-stratified resampling for the pooled comparison."""
    differences = [
        [left - right for left, right in group] for group in groups
    ]
    pairs = [pair for group in groups for pair in group]
    delta = [value for group in differences for value in group]
    rounded = [round(value, 12) for value in delta]
    lower, upper = bootstrap_ci(differences, seed=42, repeats=10_000)
    p, n_nonzero, tied, _ = wilcoxon_exact(delta)
    sign = -1 if metric == "mse_ln" else 1
    return dict(cohort=cohort, comparison=comparison, metric=metric, n=len(pairs),
                mean_left=fmean(x for x, _ in pairs), mean_right=fmean(y for _, y in pairs),
                mean_delta=fmean(delta), wins=sum(sign * v > 0 for v in rounded),
                ci95_low=lower, ci95_high=upper, p_exact=p,
                zero_differences=len(pairs)-n_nonzero, tied_ranks=tied, p_holm=None)


def correct(items):
    for row, p in zip(items, holm([row["p_exact"] for row in items])):
        row["p_holm"] = p
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True, type=Path, help="New directory for the table CSVs")
    parser.add_argument("--require-complete", action="store_true", help="Exit 2 if patient-level inputs are missing")
    args = parser.parse_args()

    inputs = ROOT / "results"
    main_scores = load_patient_table(inputs / "per_patient_metrics_sealed.csv")
    patients = {cohort: sorted(main_scores[cohort, "Ours"]) for cohort in COHORTS}
    manifest = json.loads((ROOT / "assets" / "sealed_lopo52_manifest.json").read_text(encoding="utf-8"))
    fold_order = {c: [f["fold"] for f in info["folds"]] for c, info in manifest["cohorts"].items()}
    if any(sorted(fold_order[c]) != patients[c] for c in COHORTS):
        raise ValueError("Patient table and frozen fold manifest disagree")
    table2, table_s2 = [], []
    for cohort in COHORTS:
        for model in MODELS:
            table2.append(dict(cohort=cohort, model=model, n=len(patients[cohort]),
                               **{m: fmean(row[m] for row in main_scores[cohort, model].values())
                                  for m in METRICS}))
    for cohort in (*COHORTS, "Pooled"):
        strata = COHORTS if cohort == "Pooled" else [cohort]
        for metric in METRICS:
            comparisons = []
            for model in MODELS:
                if model == "Ours":
                    continue
                groups = [[(main_scores[c, "Ours"][p][metric], main_scores[c, model][p][metric])
                           for p in patients[c]] for c in strata]
                comparisons.append(paired(cohort, f"DualNucST vs {model}", metric, groups))
            table_s2.extend(correct(comparisons))

    def record(mapping, key, numbers):
        if key in mapping or any(not math.isfinite(v) for v in numbers):
            raise ValueError(f"Duplicate key or nonfinite value in patient inputs: {key}")
        mapping[key] = tuple(numbers)

    ablation = {}
    for row in read_csv(inputs / "ablation_patient_metrics.csv"):
        record(ablation, (row["cohort"], row["variant"], row["metric"], row["patient"]),
               [float(row["score"]), float(row["full"])])
    axes = {}
    for row in read_csv(inputs / "bigraph_4arm_main_and_coexpr.csv"):
        if row["level"] == "patient":
            record(axes, (row["cohort"], row["treatment"], row["metric"], row["patient"]),
                   [float(row["value"]), float(row["reference_value"])])
    uni = {}
    for row in read_csv(inputs / "same_encoder_patient_metrics.csv"):
        record(uni, (row["cohort"], row["method"], row["patient"]), [float(row[k]) for k in METRICS])

    expected = {
        "HER2ST": ["Without nuclei", "Without residual centering", "Within-section nuclear permutation",
                   "Without contrastive alignment"],
        "Alex": ["Without nuclei", "Without residual centering", "Within-section nuclear permutation",
                 "Without contrastive alignment", "Without Macenko"],
        "HEST-ccRCC": ["Without nuclei", "Without residual centering", "Without contrastive alignment"],
        "COLON MAP": ["Within-section nuclear permutation"],
    }
    table_s6, table_s7, table_s8, coverage = [], [], [], []
    for c in COHORTS:
        for variant in expected[c]:
            keys = [(c, variant, metric, p) for metric in METRICS for p in fold_order[c]]
            n_available = sum(key in ablation for key in keys)
            coverage.append(dict(table="S6", cohort=c, comparison=variant,
                                 available=n_available, expected=len(keys)))
            if n_available:
                if n_available != len(keys):
                    raise ValueError(f"Incomplete patient block for {c} / {variant}")
                table_s6.extend(correct([
                    paired(c, variant, metric, [[ablation[c, variant, metric, p] for p in fold_order[c]]])
                    for metric in METRICS
                ]))
        for arm in ("No graph", "Spatial-only", "Gene-only", "Dual-axis"):
            table_s7.extend(correct([
                paired(c, arm, metric, [[axes[c, arm, metric, p] for p in fold_order[c]]])
                for metric in METRICS
            ]))
        keys = [(c, method, p) for method in ("DualNucST", "STFlow") for p in fold_order[c]]
        n_available = sum(key in uni for key in keys)
        coverage.append(dict(table="S8", cohort=c, comparison="DualNucST vs STFlow",
                             available=n_available, expected=len(keys)))
        if n_available == len(keys):
            table_s8.extend(correct([
                paired(c, "DualNucST vs STFlow", metric,
                       [[(uni[c, "DualNucST", p][i], uni[c, "STFlow", p][i]) for p in fold_order[c]]])
                for i, metric in enumerate(METRICS)
            ]))

    args.out_dir.mkdir(parents=True, exist_ok=False)
    for name, rows in (("Table_2", table2), ("Table_S2", table_s2), ("Table_S6", table_s6),
                       ("Table_S7", table_s7), ("Table_S8", table_s8), ("coverage", coverage)):
        path = args.out_dir / f"{name}.csv"
        write_csv(path, rows)
        print(f"{name}: {len(rows)} rows")
    missing = [r for r in coverage if r["available"] != r["expected"]]
    for r in missing:
        print("MISSING", r["table"], r["cohort"], r["comparison"], f'{r["available"]}/{r["expected"]}')
    print(f"COMPUTED; incomplete comparison blocks: {len(missing)}")
    return 2 if args.require_complete and missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
