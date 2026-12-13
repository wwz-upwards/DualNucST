"""Export paper statistics from the single sealed patient-level CSV (stdlib only)."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean, median

COHORTS = {"HER2ST": 7, "Alex": 6, "HEST-ccRCC": 24, "COLON MAP": 15}
MODELS = ("Ours", "STFlow", "TRIPLEX", "mclSTExp", "BLEEP", "HisCMCL")
METRICS = ("pcc_m", "pcc_h", "mse_ln")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def shape(catalog):
    expected = {(c, m) for c in COHORTS for m in MODELS}
    if set(catalog) != expected:
        raise ValueError("Expected four cohorts and six models")
    for c, n in COHORTS.items():
        reference = set(catalog[c, "Ours"])
        if len(reference) != n or any(set(catalog[c, m]) != reference for m in MODELS):
            raise ValueError(f"{c}: models do not share all {n} patients")


def ingest(path):
    source = json.loads(path.read_text(encoding="utf-8"))["cohorts"]
    catalog = {(c, m): rows["patients"]
               for c, cohort in source.items() for m, rows in cohort["models"].items()}
    shape(catalog)
    rows = [dict(cohort=c, patient=p, model=m, **{k: v[k] for k in METRICS})
            for c in COHORTS for m in MODELS for p, v in sorted(catalog[c, m].items())]
    for c in COHORTS:
        for m in MODELS:
            means = [mean(v[k] for v in catalog[c, m].values()) for k in METRICS]
            if any(abs(a - b) > 1e-12 for a, b in zip(means, source[c]["models"][m]["native_or_full"])):
                raise ValueError(f"{c} {m}: archived mean differs from patient scores")
    return rows


def load_patient_table(path):
    results = defaultdict(dict)
    for r in read_csv(path):
        key, p = (r["cohort"], r["model"]), r["patient"]
        values = {k: float(r[k]) for k in METRICS}
        if not p or p in results[key] or not all(map(math.isfinite, values.values())):
            raise ValueError(f"Invalid patient record {key} {p}")
        results[key][p] = values
    shape(results)
    return results


def wilcoxon_exact(differences):
    """Conditional two-sided sign-permutation distribution of the signed-rank statistic."""
    d = sorted((abs(v), v > 0) for delta in differences if (v := round(delta, 12)) != 0.0)
    if not d:
        return 1.0, 0, 0, 0.0
    ranks, signs, ntied = [], [], 0
    i = 0
    while i < len(d):
        j = i + 1
        while j < len(d) and d[i][0] == d[j][0]:
            j += 1
        # Twice the average rank is integral, even for ties.
        ranks.extend([i + 1 + j] * (j - i))
        signs.extend(sign for _, sign in d[i:j])
        ntied += (j - i) if j - i > 1 else 0
        i = j
    total = sum(ranks)
    positive = sum(r for r, sign in zip(ranks, signs) if sign)
    statistic = min(positive, total - positive)
    counts = [1] + [0] * statistic
    for r in ranks:
        for k in range(statistic, r - 1, -1):
            counts[k] += counts[k - r]
    exact = min(1.0, 2 * sum(counts) / (1 << len(ranks)))
    return exact, len(ranks), ntied, statistic / 2


def holm(values):
    indices = sorted(range(len(values)), key=values.__getitem__)
    corrected = [0.0] * len(values)
    bound = 0.0
    for rank, i in enumerate(indices):
        bound = min(1.0, max(bound, (len(values) - rank) * values[i]))
        corrected[i] = bound
    return corrected


def percentile(values, p):
    k = p * (len(values) - 1)
    i = int(k)
    return values[i] + (k - i) * (values[min(i + 1, len(values) - 1)] - values[i])


def bootstrap_ci(groups, seed=42, repeats=10_000):
    """Patient-paired mean difference. Retain cohort sizes in combined resampling."""
    if not groups or any(not cohort for cohort in groups):
        raise ValueError("Bootstrap strata must be nonempty")
    rng = random.Random(seed)
    n = sum(map(len, groups))
    draws = sorted(sum(sum(rng.choices(group, k=len(group))) for group in groups) / n
                   for _ in range(repeats))
    return percentile(draws, .025), percentile(draws, .975)


def effect(groups):
    d = [v for group in groups for v in group]
    signed = [round(v, 12) for v in d]
    p, n_nonzero, n_tied, w = wilcoxon_exact(d)
    lo, hi = bootstrap_ci(groups)
    return dict(n=len(d), mean_delta=mean(d), median_delta=median(d), ci95_low=lo, ci95_high=hi,
                n_positive=sum(x > 0 for x in signed), n_negative=sum(x < 0 for x in signed),
                n_zero=len(d) - n_nonzero, n_tied_nonzero=n_tied,
                signed_rank_statistic=w, p_exact_two_sided=p)


def comparisons(data, names):
    for k in METRICS:
        rows = []
        for m in MODELS[1:]:
            groups = [[p[k] - data[c, m][patient][k] for patient, p in sorted(data[c, "Ours"].items())]
                      for c in names]
            base = m
            rows.append(dict(cohort=names[0] if len(names) == 1 else "Pooled",
                             metric=k, baseline=base, delta="Ours_minus_baseline",
                             **effect(groups)))
        for row, adjusted in zip(rows, holm([r["p_exact_two_sided"] for r in rows])):
            yield dict(row, p_holm_5_baselines=adjusted)


def acceptance(t3, pooled):
    selected = {(r["cohort"], r["baseline"]): r for r in t3 + pooled if r["metric"] == "pcc_m"}
    expected = {("Alex", "STFlow"): "0.0303", ("Alex", "TRIPLEX"): "0.0570",
                ("Pooled", "STFlow"): "0.0305", ("Pooled", "TRIPLEX"): "0.0564",
                ("Pooled", "BLEEP"): "0.0825"}
    for key, value in expected.items():
        if f"{selected[key]['median_delta']:.4f}" != value:
            raise ValueError(f"{key}: sealed median drift")
    for m in ("mclSTExp", "BLEEP", "HisCMCL"):
        row = selected["Pooled", m]
        if row["n_positive"] != 52 or row["p_exact_two_sided"] != 2 ** -51:
            raise ValueError(f"Pooled {m}: wrong all-positive exact P")
    for c, value in (("HER2ST", .078125), ("Alex", .15625)):
        if min(selected[c, m]["p_holm_5_baselines"] for m in MODELS[1:]) != value:
            raise ValueError(f"{c}: exact Holm mismatch")


def write_outputs(source, root):
    root.mkdir(parents=True, exist_ok=True)
    long = root / "per_patient_metrics_sealed.csv"
    write_csv(long, ingest(source))
    data = load_patient_table(long)
    table2 = [dict(cohort=c, model=m, n=len(data[c, m]),
                   **{k: mean(v[k] for v in data[c, m].values()) for k in METRICS})
              for c in COHORTS for m in MODELS]
    t3 = [row for c in COHORTS for row in comparisons(data, (c,))]
    pooled = list(comparisons(data, tuple(COHORTS)))
    acceptance(t3, pooled)
    write_csv(root / "table2_sealed.csv", table2)
    write_csv(root / "table3_wilcoxon_holm.csv", t3)
    write_csv(root / "pooled_summary_with_ci.csv",
              [dict(scope="pooled_stratified", **r) for r in pooled] +
              [dict(scope="within_cohort", **r) for r in t3])
    rule = dict(state="PASS", source_sha256=digest(source), patient_table_sha256=digest(long),
                cohorts=COHORTS, patient_model_rows=312,
                exact_rule="round paired differences to 12 decimal places, omit zeros, average ranks for tied absolute differences, enumerate the sign-sum distribution by integer DP; two-sided inclusive doubled tail",
                holm="separate for each cohort (or pooled) and metric, across five baselines",
                bootstrap=dict(seed=42, repeats=10000, interval="percentile", pooled="resample patients independently within cohort, fixed stratum sizes",
                               estimand="paired mean difference; Ours minus baseline for all metrics"))
    (root / "table2_table3_export_receipt.json").write_text(json.dumps(rule, indent=2)+"\n", encoding="utf-8")
    print("paper_TABLES_PASS patients=52 patient_model_rows=312 exact_all_positive=4.440892098500626e-16")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    write_outputs(args.summary, args.out_dir)
