# Reproducibility and input provenance

## Patient-level inputs

The [source hashes](results/source_checksums.json) identify the frozen local tables from which the release CSVs were derived. The table replay evaluates no new predictions and uses no raw patient data or checkpoints.

| Input | Contents and lineage |
|---|---|
| `per_patient_metrics_sealed.csv` | 312 records, six methods for each of 52 held-out patients, already averaged across sections |
| `bigraph_4arm_main_and_coexpr.csv` | Four graph configurations and their patient and cohort summaries. Replay reads only rows at patient level. |
| `same_encoder_patient_metrics.csv` | STFlow for all 52 patients and DualNucST for HEST-ccRCC and COLON MAP. The COLON MAP DualNucST scores are reconstructed from the matching patient STFlow score plus the archived signed paired difference. |
| `ablation_patient_metrics.csv` | Paired full and variant metrics for HER2ST, Alex and HEST-ccRCC without contrastive alignment, and for within-section nuclear permutation in COLON MAP |
| `Supplementary_Data_S1_Gene_Panels.csv` | Ordered measured RNA axes. All four primary axes match the ordered label-axis hashes. The Xenium order comes from the aligned donor manifest. |
| `assets/sealed_lopo52_manifest.json`, `assets/xenium_donor_folds.json` | Archived patient and section identifiers. Each patient's sections are restricted to a single fold role. The Xenium manifest identifies the held-out donor and the non-test pool without inventing inner-validation assignments. |

The patient files omit raw coordinates, expression, images and individual clinical attributes. Original assets and weights remain available under upstream terms.

## Statistical replay

PCC(M) is the mean per-gene spatial Pearson correlation. PCC(H) evaluates up to 50 genes by mean measured expression on the scored section. Undefined correlations are zero. MSE in the log10 expression space is multiplied by ln(10) squared for reporting. Sections have equal weight within each patient and patients have equal weight within each cohort.

The exact signed-rank calculation rounds differences to 12 decimals before omitting zeros and assigning average ranks for tied magnitudes. A sign-permutation distribution gives the two-sided P value. Table S2 adjusts five baseline comparisons within each cohort and metric, including a separate pooled family. Tables S6–S8 replay Holm across the three reported expression metrics for each contrast and cohort. Confidence intervals are percentile intervals for paired means, with 10,000 draws and seed 42. The pooled bootstrap retains cohort sizes. The code preserves the frozen patient order when replaying the ablation, graph and same-encoder intervals. Interval coverage reflects the archived patient predictions and does not include retraining variance.

## Manuscript reconciliation

- Table 2 is reproducible from the 312 records. Alex STFlow uses the UNI-1024 result.
- Table S2 uses separate raw P values for the COLON MAP comparisons against STFlow and TRIPLEX, matching the replay. STFlow has 15 wins and raw P = 0.00006103515625. TRIPLEX has 14 wins and raw P = 0.0001220703125. Both adjust to 0.00030517578125.
- Table S6 has patient inputs for four comparisons. Nine listed ablation blocks still need their original patient files.
- The Table S7 value for the COLON MAP PCC(M) difference is +0.0047, rounded from the replay value of 0.004747599.
- Table S8 has complete pairs for HEST-ccRCC and COLON MAP. HER2ST and Alex still need DualNucST's per-patient same-encoder inputs. The script lists missing comparisons in `coverage.csv`.
- Tables S1, S3, S4, S5, S9 and S10 are outside the paired replay command. S1's machine-readable panels and folds are shipped as metadata.

## Training and prediction lineage

The training engine uses validation-patient scores and a frozen validation-selected direct-branch weight. It preserves the historical random streams. Feature scaling, expression reference retrieval and the gene basis use training sections. Exact Bi-Graph uses the target section coordinates and a training-only gene basis. The package keeps baseline predictions external through ordered-axis and checksum validation. Archived numerical-only arrays require an independently established producer-axis record. The default configuration is in [configs/default_config.json](configs/default_config.json).
