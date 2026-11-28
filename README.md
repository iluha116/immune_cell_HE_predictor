# Learning Immune State from Tissue Morphology

Research software for testing how much local immune composition and functional
state can be recovered from H&E morphology using pathology foundation models and
paired spatial transcriptomics.

The current implementation and measured results are summarized in the dated
research report at `output/pdf/immune_morphology_project_summary_2026-11-28.pdf`.

The initial workflow is:

```text
HEST H&E patches -> frozen UNI v1 -> versioned feature cache -> immune-state model
```

The scientific goal is broader than gene-expression prediction. In particular,
the project will test whether morphology predicts functional immune programs after
accounting for local immune-cell composition. No scientific results are claimed at
the current implementation stage.

## Current status

Implemented:

- Installable `src/immune_morphology` package with framework-independent protocols.
- Barcode-preserving HEST HDF5 patch streaming.
- Frozen UNI v1 adapter with CPU, Apple MPS, and NVIDIA CUDA device selection.
- Atomic, checksummed HDF5 feature storage with encoder and preprocessing metadata.
- Sample-level resumable multi-sample extraction and structured failure reporting.
- Disk-aware HEST cohort acquisition, validation, and patch cleanup.
- Versioned breast-cancer Visium cohort membership and conservative group IDs.
- Chunked raw-count validation and configuration-driven immune target preparation.
- Dated cohort/target QC with gene coverage, sparsity, coherence, technical-depth
  associations, and static figures.
- A separate v2 target panel adding cohort-covered CD8, NK, and total-immune
  proxies without replacing the original six-target artifacts.
- Strict barcode-aligned supervised datasets with explicit alignment audits.
- Leave-one-group-out ridge evaluation with training-fold-only scaling and
  group-level bootstrap summaries.
- Generic PyTorch regression, nested group-aware early stopping, final-fold
  refitting, and atomic MLP checkpoints.
- Synthetic unit tests that do not load UNI, access the network, or require a GPU.

Next: use the target-QC evidence to choose a robust sparse-label strategy and assay
scope before introducing training-only composition adjustment.

## Installation

Python 3.11 or newer is required. Activate the intended environment before
installing; do not mix a bare `pip` from another interpreter.

```bash
conda activate immune_morphology
python --version
python -m pip --version
python -m pip install -e ".[dev]"
python -c "import immune_morphology; print(immune_morphology.__version__)"
```

Both version commands should point into the same Conda environment. Run the
development checks with that same interpreter:

```bash
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy src/
```

## Repository architecture

The application workflows depend on structural interfaces in `core/interfaces.py`.
Concrete HEST, HDF5, UNI, and scikit-learn implementations are injected at the
script composition root. Core domain code does not import PyTorch, h5py, timm, or
scikit-learn.

```text
configs/                    versioned experiment and signature definitions
scripts/                    command-line composition roots
src/immune_morphology/
  core/                     domain entities and Protocol interfaces
  data/                     HEST and feature-store adapters
  encoders/                 hardware and foundation-model adapters
  models/                   regression implementations and architectures
  pipelines/                application workflows
tests/unit/                 offline synthetic tests
```

Notebooks are for exploration and visualization; reusable logic belongs in the
package.

## Feature-cache design

Each sample is stored as `FEATURE_DIR/ENCODER_NAME/SAMPLE_ID.h5`. The artifact
contains float32 embeddings, ordered barcodes, sample identity, declared model
version, embedding dimension, preprocessing fingerprint, schema version, and a
SHA-256 content checksum. LZF compression keeps reads fast and HDF5 is portable,
widely supported, and appropriate for dense numerical matrices.

Writes use a temporary file in the destination directory. The file is marked
complete, reopened and validated, then atomically renamed. A failed or interrupted
write therefore cannot masquerade as a completed sample. Existing artifacts are
never silently overwritten. A cache with different encoder metadata fails with a
compatibility error instead of being skipped.

Sample-level resumption is intentional for the first milestone. One Visium sample's
embeddings are small enough to hold in memory (TENX39 is roughly 10 MiB at
2,513 x 1,024 float32 values), while histology patches are still streamed in
batches. If later platforms produce much larger per-sample matrices, the store can
be extended with a batch journal without changing the encoder or patch protocols.

## Running real UNI extraction

UNI is gated. First request and accept access on the
[official UNI model page](https://huggingface.co/MahmoodLab/UNI), observe its
research-use license, and authenticate on each computer:

```bash
hf auth login
```

The first extraction may download the model weights into the Hugging Face cache.
Subsequent runs reuse that cache. Logging distinguishes model/weight preparation,
device transfer, and image inference. UNI is loaded lazily, so a run in which every
requested sample has a valid cache does not initialize the model at all.

Mac with Apple silicon (start conservatively on a MacBook Air):

```bash
python scripts/extract_embeddings.py \
  --data-dir data/hest \
  --feature-dir data/features \
  --sample-id TENX39 \
  --device mps \
  --batch-size 8
```

CPU workstation:

```bash
python scripts/extract_embeddings.py \
  --data-dir data/hest \
  --feature-dir data/features \
  --sample-id TENX39 \
  --device cpu \
  --batch-size 16
```

NVIDIA workstation or Colab GPU:

```bash
python scripts/extract_embeddings.py \
  --data-dir data/hest \
  --feature-dir data/features \
  --sample-id TENX39 \
  --device cuda \
  --batch-size 32
```

Repeat `--sample-id` to process multiple samples. Re-running the same command skips
complete compatible samples. Batch sizes are starting points: lower them after an
out-of-memory error and increase them only after observing available memory. In
Colab, clone or upload the repository and required HEST files, install the package,
authenticate with `huggingface_hub.notebook_login()`, then run the CUDA command.
Copy `data/features/` back to durable storage before the Colab runtime ends.

The feature artifacts can be transferred between machines and loaded with
`Hdf5FeatureStore` without importing or initializing UNI.

```python
from pathlib import Path

from immune_morphology.data.feature_store import Hdf5FeatureStore

store = Hdf5FeatureStore(Path("data/features"))
metadata = store.read_encoder_metadata("TENX39", "uni_v1")
features = store.load("TENX39", metadata)
```

## Disk-aware cohort extraction

The initial whole-transcriptome cohort is defined in
`configs/hest_breast_visium.yaml`. It contains seven human breast-cancer Visium
samples and pins the HEST dataset revision used to select them. TENX13 and TENX14
share a conservative group because they are sections from the same tissue block.
TENX23 is excluded because it is a targeted 1,056-gene panel paired with the
whole-transcriptome TENX24 specimen.

Inspect the manifest without downloading or loading UNI:

```bash
python scripts/extract_hest_cohort.py --list-samples
```

Process the complete cohort sequentially on Apple MPS:

```bash
python scripts/extract_hest_cohort.py \
  --data-dir data/hest \
  --feature-dir data/features \
  --device mps \
  --batch-size 8 \
  --minimum-free-gib 2 \
  --delete-patches-after-validation
```

The command handles one sample at a time. It skips compatible feature artifacts,
downloads only missing assets, validates each atomic feature artifact, and then
deletes only that sample's patch HDF5 when the explicit cleanup flag is present.
Expression H5AD files are always retained for target preparation. A failed sample's
patch file is retained for retry. An interrupted run can be restarted with the same
command; completed samples are checksum-validated and skipped.

Use repeated `--sample-id` options for a subset, for example:

```bash
python scripts/extract_hest_cohort.py \
  --sample-id TENX13 \
  --sample-id TENX14 \
  --device mps \
  --delete-patches-after-validation
```

The 2 GiB free-space guard is checked before every new sample download. It can be
raised with `--minimum-free-gib`. The UNI model cache is shared across the cohort
and should be retained until all desired samples have been embedded.

## Preparing immune targets

Prepare the six provisional signatures after embedding the cohort:

```bash
python scripts/prepare_targets.py \
  --data-dir data/hest \
  --target-dir data/targets \
  --fail-fast
```

The expression adapter reads backed AnnData files in chunks, validates every stored
matrix value as finite, nonnegative, and integer-valued, compares computed library
sizes with `obs.total_counts`, and materializes only configured signature genes.
Each target is the mean of `log1p(10,000 * gene_count / library_size)` across its
genes. This normalization is observation-local; target standardization for models
is learned separately inside each training fold.

Prepared targets retain all expression barcodes, spatial coordinates, group IDs,
library sizes, normalization metadata, the signature fingerprint, and the pinned
HEST revision. They are written atomically and checksummed like feature artifacts.

The original six-target panel remains version 1. Version 2 appends provisional CD8,
NK, and total-immune composition proxies and writes to a different cache:

```bash
python scripts/prepare_targets.py \
  --signatures configs/signatures_v2.yaml \
  --target-dir data/targets_v2 \
  --fail-fast
```

V2 uses CD8A alone because CD8B is absent from the TENX68 and NCBI776 feature
spaces. It does not average a different gene set per sample. These proxies are
spot-level normalized RNA scores, not deconvolved cell fractions.

## Target and cohort quality control

Audit raw counts, metadata, candidate-gene coverage, and both v1 and appended v2
targets without loading UNI or image patches:

```bash
python scripts/run_target_qc.py --date 2026-11-28
```

The command writes tables, seven summary figures, a complete run record, and a
barcode-preserving compressed score table under
`results/YYYY-MM-DD/target_qc/`. It quantifies per-gene detection and contribution,
all-gene-zero fractions, within-signature correlations, target distributions,
library size, detected genes, and target associations with technical depth.
Threshold flags are review aids rather than biological pass/fail labels.

The 2026-11-28 audit covers 26,218 expression spots. This is 127 more than the
26,091 supervised observations because those expression barcodes lack matching
image embeddings; model datasets continue to join strictly by `(sample_id,
barcode)`. The audit also makes the assay mixture explicit: four fresh-frozen WTA
slides, one FFPE slide, and two CytAssist slides. See the dated
`INTERPRETATION.md` for measured findings and caveats.

## Grouped ridge baseline

Run the configuration-driven baseline:

```bash
python scripts/run_ridge_baseline.py --config configs/uni_ridge.yaml
```

The dataset assembler joins targets to features by `(sample_id, barcode)` and
reports unmatched rows. Evaluation uses leave-one-biological-group-out folds;
TENX13 and TENX14 are held out together. Every fold receives a fresh ridge model.
Feature standardization, target mean, and target scale are fit on outer-training
groups only. Alpha is fixed in the versioned configuration rather than selected on
the six-group evaluation set.

Local, git-ignored outputs include per-spot held-out predictions, per-slide metrics,
group-bootstrap summaries, alignment counts, and run metadata under
`results/uni_ridge_visium_logo/`.

## Training the MLP

The MLP receives one cached 1,024-dimensional UNI embedding per spot and predicts
the same six RNA-derived signature labels as Ridge. UNI remains frozen and no image
patches or model weights are loaded during MLP training.

Every outer biological group is tested exactly once. Within each outer fold, one
remaining group is used only to select the early-stopping epoch. A fresh MLP is
then refit for that many epochs on all outer-training groups before predicting the
held-out group. Consequently, preprocessing, early stopping, and prediction never
use the outer test tissue.

Run a short end-to-end smoke test into separate output directories:

```bash
python scripts/run_mlp_experiment.py \
  --device mps \
  --max-epochs 3 \
  --patience 2 \
  --results-dir results/uni_mlp_smoke \
  --checkpoint-dir checkpoints/uni_mlp_smoke
```

Then run the versioned experiment configuration:

```bash
python scripts/run_mlp_experiment.py --device mps
```

Use `--device cpu` on a CPU-only workstation or `--device cuda` with an NVIDIA
GPU. The default `auto` setting selects CUDA, then MPS, then CPU. One configured
seed performs six epoch-selection fits plus six fresh final refits. Fold training
counts, selected epochs, validation losses, and final losses are written to
`training_by_fold.csv`; final fold models and their fitted scalers are stored under
`checkpoints/uni_mlp_visium_logo/`.

## Spatial diagnostics

Render measured, Ridge, MLP, and residual maps from the held-out prediction files:

```bash
python scripts/render_spatial_diagnostics.py --date 2026-11-28
```

The command joins Ridge and MLP outputs strictly by `(sample_id, barcode)`, verifies
that measured values, coordinates, folds, and training means agree, and never
refits a model. It uses local downscaled H&E thumbnails when available and does not
download full patch data.

Outputs are stored under `results/YYYY-MM-DD/spatial_diagnostics/` and include:

- H&E-overlaid measured, predicted, and residual maps for every sample and target.
- Calibration scatter plots and score/residual distributions.
- Per-sample Pearson, Spearman, R², and RMSE heatmaps.
- Paired MLP-minus-Ridge comparison heatmaps.
- Calibration slopes, biases, and descriptive residual Moran's I statistics.
- A figure manifest and checksummed run metadata.

The date folder is intentionally ignored by Git as a generated research artifact.

## Zero-aware held-out evaluation

Decompose the existing out-of-fold predictions into detection and positive-score
intensity without retraining either model:

```bash
python scripts/run_zero_aware_evaluation.py --date 2026-11-28
```

Detection means a measured score greater than zero, or at least one detected gene
from the configured signature. The analysis reports AUROC, average precision and
gain over prevalence, then calculates correlation, RMSE, and slope only among
positive spots. Metrics are retained for every held-out biological group and
summarized with a group bootstrap. Outputs are written to
`results/YYYY-MM-DD/zero_aware_evaluation/`.

This decomposition is diagnostic: a zero can reflect RNA capture or assay design
as well as biological absence. It does not turn provisional signatures into direct
cell-presence or cell-intrinsic-state labels.

## Data and experimental safeguards

- Never infer correspondence from row order; join by sample ID and barcode.
- Never use random neighboring-spot train/test splits for generalization claims.
- Fit normalization, residualization, feature transforms, and hyperparameters on
  training patients only.
- Treat patient, not spatial spot, as the biological replicate for uncertainty.
- Verify count provenance, identifiers, signature coverage, missingness, and cohort
  metadata before preparing labels.
- Residualized spot-level exhaustion scores are not direct measurements of
  cell-intrinsic T-cell exhaustion.
- For future Xenium work, consider ScConcept-based reference-cell matching only
  after selecting a disease- and tissue-appropriate single-cell reference; treat
  inferred matches as labels requiring validation, not automatic ground truth.
- Do not commit HEST data, feature caches, checkpoints, credentials, or restricted
  foundation-model weights.
