## 12. Leave-one-scenario-out experiment
For each held-out scenario: the held-out insiders appear **only** in the test set, and validation (early stopping, GBDT choice, threshold) uses training scenarios only. Results are checkpointed after every fold to `LOSO_results_per_fold.csv`.
