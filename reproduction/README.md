# DualNucST statistical reproduction

This standalone bundle supplements the archived v1.0.0 code release with the
table numbering and statistical inputs of the revised manuscript. It performs
CPU-only statistical replay with the Python 3.10+ standard library.

```sh
python -B scripts/reproduce_paper_tables.py --out-dir replay --require-complete
```

The command verifies package checksums before computing any results. It returns
1 if any required input block is incomplete or if any printed number in the
reference CSV differs from the replay. The output includes per-table CSVs,
paired-statistics CSVs, `coverage.csv`, and `manuscript_check.csv`. Compare
`manuscript_check.csv` with the supplied manuscript revision before archiving
a new version.

## Input and statistics

- `results/patient_scores.csv` contains end-point scores with consistent,
  cohort-scoped pseudonyms. The Xenium rows retain anonymous donor-to-section
  groupings. The HisCMCL 32-LOO comparison uses section-level scores.
- `results/archived_observations.csv` contains archived Moran's I summaries,
  Patient-equal gene PCCs for the Wang gene medians, cited published reference
  entries, and hardware measurements. Published values are transcribed for
  reference. The archived cohort-level Moran's I values are read directly.
- `results/frozen_transfer_manifest.json` specifies the ordered 101-gene
  panel, sample roster, and archived prediction SHA256 digests. This bundle
  verifies the manifest and uses paired scores for statistical replay.
- `results/manuscript_values.csv` records printed numeric checks, with page
  references. Reported values are checked at their printed precision.
- Paired differences are left minus right. Lower MSE and higher PCC count as
  wins. Wilcoxon tests use the exact two-sided conditional signed-rank
  distribution, with differences rounded to 12 decimal places for zero and
  tie handling. The paired percentile bootstrap uses 10,000 draws and seed
  42. Pooled analyses resample patients independently within each cohort.
  Table S3 applies Holm adjustment across the five baselines within each
  cohort and metric. Tables S6, S7A and S9 adjust across three endpoints for
  each comparison. The S8A tables also show CI outputs for co-expression and
  pathology endpoints. The main cohort and transfer MSEs use natural-log
  expression. Path2Space uses the log10-scale MSE.
- Figure 7B used differences of displayed means for the first three
  cohorts' nuclei and slide-calibration bars. The replay exports both that
  figure value and the full-precision patient-paired difference. For
  HEST-ccRCC without slide calibration the respective four-decimal values
  are −0.0040 and −0.0039.
- The S4 STFlow 7-LOPO row can be checked against a verified aggregate.
  The strict check still requires the seven corresponding patient scores.
- The Wang four-fold note refers to simultaneous wins across the three
  comparators. The paired output also lists individual comparisons.
- The S7B output reports strict wins separately from ties. The spatial SD
  ratio extension beside S8B is provided as an additional diagnostic. The
  final PDF table reports Moran's I.

This bundle contains score and measurement manifests. Training, inference,
and input preparation remain documented in the model repository.
