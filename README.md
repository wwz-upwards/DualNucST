# DualNucST

[Software archive v1.0.0](https://doi.org/10.5281/zenodo.25143859) ·
[MIT license](LICENSE) · [Citation metadata](CITATION.cff)

DualNucST predicts spot-level spatial gene expression from H&E histology. It combines
nucleus-guided regression, retrieval from a training-only expression bank, and
closed-form spatial and gene-axis Bi-Graph refinement. Fusion weights are selected on
validation data. Cohort-specific preprocessing and fold provenance are documented in
[PROVENANCE.md](PROVENANCE.md).

![DualNucST architecture and workflow](DualNucST-github.png)

## Repository structure

```text
DualNucST/
├── DualNucST-github.png           # Framework overview
├── README.md
├── LICENSE
├── CITATION.cff
├── PROVENANCE.md
├── environment.yml
├── requirements.txt
├── Supplementary_Data_S1_Gene_Panels.csv
├── assets/                       # Study folds and reference statistics
├── configs/                      # Default model configuration
├── demo/synthetic_fixture.npz    # Bundled smoke-test input
├── dualnucst/                    # Model, inference, and Bi-Graph
├── manifests/checksums.sha256    # Repository integrity manifest
├── results/                      # Archived patient-level scores
├── scripts/                      # Training, evaluation, and statistical replay
└── reproduction/                 # Revised-manuscript CPU statistics bundle
    ├── checksums.sha256
    ├── Supplementary_Data_S1_Gene_Panels.csv
    ├── results/
    └── scripts/
```

The evaluation quick start generates `inputs/` locally. This repository includes
the revised-manuscript statistics bundle under [reproduction/](reproduction/README.md).

## Statistical replay

The repository includes a CPU replay of the v1.0.0 statistics using
[Python 3.10 or later](https://www.python.org/downloads/):

```bash
python -B scripts/reproduce_paper_tables.py --out-dir replay_v100
```

The archived script uses the original supplementary table numbering and records
input coverage in `replay_v100/coverage.csv`. To check the revised manuscript
using the bundled statistics, run:

```bash
python -B reproduction/scripts/reproduce_paper_tables.py --out-dir replay
```

Both replays use the Python standard library. The revised bundle verifies its
checksums and reports 72/72 Table 2 values and 586/586 printed numerical checks.
It writes per-table CSVs, paired estimates and tests, `coverage.csv`, and
`manuscript_check.csv`. The paired summaries include two-sided exact Wilcoxon tests,
Holm adjustment, and percentile 95% confidence intervals from 10,000 paired
bootstrap draws. The Table S4 Path2Space 7-LOPO STFlow row uses verified archived
means because the seven patient-level records are missing. With `--require-complete`,
the revised replay exits 1 and reports that block.

## CPU setup and synthetic examples

The manuscript used Python 3.10.12 and PyTorch 2.5.1 with CUDA 12.4
(Supplementary Table S2). The commands below install the matching CPU release
from the repository root.

```bash
conda env create -f environment.yml
conda activate dualnucst
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

python scripts/verify_paper_numbers.py
python scripts/smoke_demo.py
```

The verifier prints the archived DualNucST Table 2 means for four cohorts
(52 patients). The smoke test prints JSON metrics from the bundled synthetic
fixture. Neither command downloads model weights or datasets.

Generate a separate synthetic manifest to exercise the evaluation CLI:

```bash
python scripts/make_demo_inputs.py --out-dir inputs
python scripts/eval_predictions.py --manifest inputs/eval.json
python scripts/eval_predictions.py --manifest inputs/eval.json --fusion-mode full --prediction-dir outputs/full
```

Each evaluation prints patient and cohort metrics as JSON. The first uses the
default `linear` mode. The second applies Bi-Graph and writes
`outputs/full/0001.npz`. The export directory must be new. These commands use
synthetic labels and predictions.

## Datasets and folds

These counts describe the benchmark subsets used in the manuscript.
The [ordered gene panels](Supplementary_Data_S1_Gene_Panels.csv),
[52 patient folds](assets/sealed_lopo52_manifest.json), and
[four Xenium donor folds](assets/xenium_donor_folds.json) identify the study inputs.

| Cohort | Platform and preservation | Benchmark coverage | Genes | Source |
| --- | --- | --- | ---: | --- |
| HER2ST | ST, 100 μm, fresh frozen | 7 patients, 32 sections | 785 | [Zenodo](https://doi.org/10.5281/zenodo.4751624), [project code](https://github.com/almaan/her2st) |
| Alex | 10x Visium, 55 μm, frozen/FFPE | 6 patients, 6 sections | 685 | [Wu et al. on Zenodo](https://doi.org/10.5281/zenodo.4739739) |
| HEST-ccRCC | 10x Visium, 55 μm, FFPE | 24 patients, 24 sections | 654 | [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest), [GSE175540](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE175540) |
| COLON MAP | 10x Visium, 55 μm, FFPE | 15 patient groups, 27 capture areas | 785 | [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest), [HTAN Vanderbilt](https://portal.imaging.datacommons.cancer.gov/collections/htan_vanderbilt/) |
| 10x Xenium Breast | 10x Xenium, FFPE | 4 donors, 11 sections | 541 | [HEST-1k](https://huggingface.co/datasets/MahmoodLab/hest), [10x Genomics](https://www.10xgenomics.com/datasets/xenium-ffpe-human-breast-biomarkers) |

The four main cohorts use leave-one-patient-out evaluation. Xenium uses
leave-one-donor-out evaluation with retraining. The separate frozen HER2ST → Alex
experiment uses 101 shared genes. HEST-1k file downloads require an account and
acceptance of the dataset terms. Obtain original images, count matrices, and
encoder weights from their respective sources.

## Prediction stages and metrics

- `direct` uses the direct regression output.
- `linear` (default) combines direct and retrieved predictions using the
  validation-selected direct weight `w`.
- `mean_aligned` shifts the retrieved per-gene means to the direct means before
  blending.
- `full` applies Bi-Graph after `linear`. It solves the spatial PPR linear
  system with `k = 6` and `alpha = 0.45`, then combines the residual and its
  projection into a training-fitted gene covariance subspace (rank 32)
  with weights `0.5 : 0.5`.

The primary benchmark uses `log10(1 + CP10K)` targets. The evaluation CLI
reports PCC(M), PCC(H), and both MSE scales. For these targets,
`mse_ln = mse_log10 * ln(10)^2`. Section scores are averaged within each patient,
then patients are weighted equally. See the [evaluation CLI](scripts/eval_predictions.py)
and [provenance notes](PROVENANCE.md) for input contracts and study-specific exceptions.

Alex STFlow in Table 2 uses UNI-1024. The GenBio-PathFM variant is a separate
comparison. HisCMCL is a reimplementation under the common protocol. See the
[baseline contract](assets/baseline_contract.json).

## Citation and contact

Cite the manuscript and the [archived software release](https://doi.org/10.5281/zenodo.25143859).
The repository provides machine-readable [citation metadata](CITATION.cff).

For questions or bug reports, open a [GitHub issue](https://github.com/wwz-upwards/DualNucST/issues)
or contact [wwz@hainanu.edu.cn](mailto:wwz@hainanu.edu.cn).
