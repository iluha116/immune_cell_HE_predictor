# Project guidance

## Scientific objective

Test how much local immune composition and functional state is recoverable from H&E
morphology using paired HEST spatial transcriptomics and pathology foundation
models. The central question is whether morphology predicts functional programs,
including composition-adjusted variation, beyond recognizing immune abundance.
Do not invent biological results or equate poor prediction with biological
impossibility.

## Architecture

- Use the installable `src/immune_morphology` package; notebooks are consumers.
- Keep domain entities and `typing.Protocol` interfaces independent of PyTorch,
  timm, h5py, Scanpy, and scikit-learn.
- Inject `PatchSource`, `ImageEncoder`, `FeatureStore`, and `Regressor`
  implementations at composition roots.
- Prefer small typed modules, dataclasses, composition, and stateless functions.
- Add abstractions only at realistic replacement boundaries.
- Preserve `(sample_id, barcode)` identities. Never align images and expression by
  row position.
- Keep signature definitions and experiments in versioned configuration.

## Experimental constraints

- Restrict the initial cohort to human breast cancer measured with conventional
  10x Visium.
- Use `configs/hest_breast_visium.yaml` as the versioned initial cohort manifest;
  keep TENX13 and TENX14 in the same evaluation group and retain documented sample
  exclusions.
- Verify raw counts, gene identifiers, coverage, and missing values before target
  normalization.
- Fit normalization, residualization, dimensionality reduction, and model selection
  exclusively on training data.
- Split by patient/cohort, never by randomly sampled spatial neighbors.
- Report patient-level distributions and confidence intervals; spots are spatially
  correlated observations, not independent biological replicates.
- Treat composition-adjusted expression as a proxy, not a direct cell-intrinsic
  state measurement.
- Preserve the six-target `configs/signatures.yaml` v1 panel. V2 lives in
  `configs/signatures_v2.yaml` and writes to `data/targets_v2`; it appends CD8A,
  NK-marker, and PTPRC proxies. CD8B is candidate-only because TENX68 and NCBI776
  lack it.
- Before composition adjustment, review the dated target-QC evidence for severe
  target sparsity and assay-domain heterogeneity (fresh-frozen WTA, FFPE, and
  CytAssist).
- Future Xenium annotation may evaluate ScConcept reference-cell matching after a
  suitable breast-cancer reference is selected. Treat inferred matches as
  validation-requiring proxies rather than ground truth.
- The final v1 zero-aware analysis separates score detection from positive-only
  intensity ranking. It reuses out-of-fold predictions and summarizes uncertainty
  over biological groups; it does not retrain a classifier or treat zero RNA as
  proven biological absence.

## Development rules

- Target Python 3.11+, use typed public APIs and clear errors, and log long stages.
- Do not download datasets or model weights during imports, tests, or routine checks.
- Unit tests must use synthetic data and fake encoders; no GPU or credentials.
- Delete patch HDF5 files only after their persistent features pass compatibility
  and checksum validation. Retain expression H5AD files until targets are prepared.
- Do not commit data, embeddings, results, checkpoints, secrets, or restricted
  weights.
- Preserve unrelated uncommitted work.

Run before handoff:

```bash
python -m pip install -e ".[dev]"
python -c "import immune_morphology"
python -m pytest
python -m ruff check .
python -m ruff format --check .
python -m mypy src/
```
