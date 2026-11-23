## 12. Main experiment: final model, full proposed model, 12 ablations and 4 baselines, each also as a hybrid
The **hybrid (proposed-H)** rank-averages the dual-stream Transformer with gradient boosting trained on the same proposed features. If the deep model alone does not beat the strong GBDT comparator on real data, the hybrid is usually the best final model to report.
Results are checkpointed after every fold to `results_per_fold.csv`. If Kaggle stops, rerun with the remaining seeds (e.g. `SEEDS=[2]`) and concatenate the CSVs.


Every Transformer variant is also combined with the GBDT (rows `HYBRID | ...`), so each ablation is measured **at the level of the final model**. Set `ABLATION_SET = "core"` to run only the 7 key ablations.

`TABLE_wilcoxon_vs_FINAL.csv` tests the **final hybrid** against every other method (paired Wilcoxon, win counts).