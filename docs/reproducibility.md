# Reproducibility notes

## Environment

- Kaggle notebook, Python 3, one NVIDIA GPU, internet enabled (to download CERT and the sentence encoder).
- `lbzip2` is installed automatically by the data cell if missing; it is needed because the CERT `.tar.bz2` archives are multi-stream.
- Record the exact package versions of your run with `pip freeze > environment.txt`.

## Data acquisition

1. The data cell downloads the requested release from CMU KiltHub (DOI 10.1184/R1/12841247) through the Figshare API.
2. Each archive is verified against the SHA-256 checksum published on KiltHub; partial downloads are resumed.
3. r6.2 is very large: its web log is streamed during download and reduced to the fields the pipeline uses (user, date, URL and the page content of the first visit of each domain). This is lossless for every quantity in the paper.

## Determinism

- Seeds are fixed per run (`set_seed` seeds NumPy and PyTorch). The 25 paired runs use seeds 0–4 times folds 0–4.
- GPU kernels are not forced to be deterministic, so retrained models can differ slightly from run to run. Means over 25 runs should agree with the paper to within about one standard error.

## Leakage guards

- Splits are by user; no user appears in both training and test data.
- Labels come only from the CERT answer key.
- PCA, prototypes and feature scaling never use labels; the encoder-side fits use only the first 90 days of logs.
- Early stopping, the choice of GBDT feature set and the alert threshold use validation users only.
- Self-history features use only the previous four weeks.

## Expected headline numbers (mean over 25 runs)

| Release | Detection AUC-ROC | Detection AUC-PR | Recall @ 1% FPR | Insiders detected |
| --- | --- | --- | --- | --- |
| r4.2 | 0.990 | 0.678 | 0.885 | 0.954 |
| r5.2 | 0.981 | 0.773 | 0.875 | 0.958 |

The full per-fold values are in `results/<release>/results_per_fold.csv`.
