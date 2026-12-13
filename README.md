# DualNucST

<!-- Insert the version-specific Zenodo DOI badge here after depositing the release. -->

DualNucST predicts spatial gene expression from H&E using nucleus-guided regression, retrieval from training expression, and spatial and gene-axis Bi-Graph refinement.

## Install

Table S3 reports Python 3.10.12 and PyTorch 2.5.1 with CUDA 12.4. Create the CPU environment below for the included example and statistical replay. For CUDA training, replace the CPU PyTorch index with the [CUDA 12.4 index](https://download.pytorch.org/whl/cu124).

```bash
conda env create -f environment.yml
conda activate dualnucst
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Run the CPU demo

```bash
python scripts/smoke_demo.py
```

The included synthetic fixture runs the model forward pass, builds an expression reference bank from synthetic training profiles, retrieves expression, refines the fused prediction with Bi-Graph, and prints PCC and MSE. The example requires neither a download nor trained weights. Its metrics describe synthetic inputs.

## Recompute the paper tables

```bash
python scripts/reproduce_paper_tables.py --out-dir replay
```

The script reads the included CSVs and computes Table 2 and Tables S2, S6, S7 and S8 for the available patient-level arms. Table S2 uses the PCC(M) rows. The output additionally reports paired estimates for PCC(H) and MSE(ln). It produces two-sided exact signed-rank tests, Holm adjustment within the declared comparison families, and percentile 95% confidence intervals from 10,000 paired patient bootstrap draws. The pooled analysis resamples within cohorts. Full details and current coverage are in [PROVENANCE.md](PROVENANCE.md).

Use `--require-complete` to exit with status 2 when patient inputs for a reported comparison are absent. The current snapshot reproduces Table 2 and carries patient-level inputs for all Bi-Graph arms in S7, four ablation contrasts in S6, and the complete paired same-encoder comparisons for HEST-ccRCC and COLON MAP in S8. S6 and S8 still have unbundled patient-level blocks. The current manuscript also contains numeric discrepancies documented in the provenance. Source results and statistical outputs can be regenerated without GPUs.

## Data and folds

| Cohort | Frozen subset | Public data source |
|---|---|---|
| HER2ST | 7 patients, 32 sections, 785 genes | [HER2ST on Zenodo](https://zenodo.org/records/4751624) |
| Alex | 6 patients, 6 sections, 685 genes | [Breast cancer atlas on Zenodo](https://zenodo.org/records/4739739) |
| HEST-ccRCC | 24 patients, 24 sections, 654 genes | [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest) and [GSE175540](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175540) |
| COLON MAP | 15 patient groups, 27 sections, 785 genes | [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest) and [HTAN Vanderbilt](https://portal.imaging.datacommons.cancer.gov/collections/htan_vanderbilt/) |
| 10x Xenium FFPE Breast | 4 donors, 11 sections, 541 genes | [10x Genomics](https://www.10xgenomics.com/datasets/xenium-ffpe-human-breast-biomarkers) and [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest) |

The [52 patient folds](assets/sealed_lopo52_manifest.json), [four Xenium donor folds](assets/xenium_donor_folds.json) and [ordered gene panels](Supplementary_Data_S1_Gene_Panels.csv) identify study inputs. The Xenium train list identifies the non-test donor pool in the archived manifest. This is within-cohort evaluation. COLON MAP used a cohort-level target panel. The archived HER2ST and COLON MAP protocols include folds with an H&E reference from outside the training set.

Obtain the original images, count matrices, and frozen encoder weights separately under their applicable terms. The study uses GenBio-PathFM or UNI image features and CellViT nucleus features. This repository includes prepared-cache interfaces and a TorchScript adapter for registered RGB patches. Supply the frozen encoder and wrap its specific resizing and normalization in the exported module. Use the [CellViT project](https://github.com/TIO-IKIM/CellViT) for instance segmentation and nuclear embeddings. The extraction adapter does not reproduce a particular upstream WSI tiling or segmentation pipeline.

## Train and evaluate on prepared cohorts

Use `python scripts/make_demo_inputs.py --out-dir example --with-features` to generate example manifests. Each cohort manifest records the expression scale, sections, donor assignments, and fold roles. Each asset contains a relative `path` and `sha256`. Supply ordered spot and gene axes directly or with an independently hashed producer-axis record. Shapes alone cannot prove alignment.

| Asset | Required arrays |
|---|---|
| Label | `y_target`, `spot_ids`, `genes` or `gene_ids`, `pixel_xy` |
| GenBio image features | `center_features`, `ring_features`, `neighbor_index`, `ring_valid`, `ring_rxy`, `spot_ids` |
| Nuclei | `cell_emb`, `cell_rxy`, `cell_offsets`, `spot_ids` |
| UNI | `features` of width 1024 and `spot_ids` |
| Baseline predictions | `y_pred` or a manifest-selected key, `spot_ids`, `genes` or `gene_ids` |

```bash
python scripts/train_lopo.py --manifest prepared/cohorts.json --cohort HEST-ccRCC --dry-run
python scripts/train_lopo.py --manifest prepared/cohorts.json --cohort HEST-ccRCC --out-dir runs/full --device cpu --fusion-mode full
python scripts/run_ccrcc_uni1024.py --manifest prepared/cohorts.json --out-dir runs/uni --device cpu
python scripts/eval_predictions.py --manifest prepared/eval.json --fusion-mode full
python scripts/run_unified_4cohort_downstream.py --manifest prepared/cohorts.json --out-dir downstream
python scripts/plot_four_cohort_figures.py --manifest prepared/cohorts.json --out-dir figures
```

Use `--help` for the command parameters. The image extraction adapter accepts `--patches`, `--encoder`, `--dimension`, `--output` and an optional `--reference-rgb` fitted only from an appropriate reference image. For a paper replay manifest, set the frozen complete prediction stage to `full`, or provide the direct and retrieved predictions and a validated direct-branch weight. The public fusion modes are `direct`, `linear`, `mean_aligned`, and `full`. Full applies the archived unshifted weighted fusion and Bi-Graph with k=6, alpha=0.45 and rank=32. Use the mean-aligned mode only when explicitly replaying the historical alternative. The bank and gene basis are built from training expression. Test coordinates define the spatial graph. See [default settings](configs/default_config.json) for the training parameters.

## Baselines and scope

**Alex STFlow in Table 2 uses frozen UNI-1024 features (PCC(M) = 0.0584).** The separate GenBio-PathFM variant achieved **0.0722** and is excluded from the main table. The Alex UNI producer selected the best validation PCC(M), retained that model state in memory, and saved six test prediction arrays. The archived folds have no standalone checkpoints or per-fold configuration files. All reported comparisons use common registered axes and patient-level aggregation.

**HisCMCL is a reimplementation** based on the published architecture, adapted to frozen UNI-1024 features, the common log10(1 + CP10K) target, and patient-level LOPO. Its visual attention and batching were adapted. Its retrieval uses cosine top-200 candidate selection and inverse squared L2 weighting. Consult the [baseline protocol](assets/baseline_contract.json) for other adaptations. The prepared inputs and baseline prediction replay provide a common evaluation interface.

## License and citation

[MIT license](LICENSE) for repository software. See [CITATION.cff](CITATION.cff) for current citation metadata and [PROVENANCE.md](PROVENANCE.md) for the archived input boundaries. Dataset and encoder licensing is governed by the originating projects.
