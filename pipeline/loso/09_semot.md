## 9. C6: semantic anomaly in two branches, sparse (EVT) and dense (OT)
**C6a: sparse persona novelty with extreme-value aggregation (main branch).** Insider text is *sparse*: a few wikileaks, job-board or keylogger pages, or unusual emails, among hundreds of normal documents. For **every document**:
* *persona novelty* = 1 − max cosine to all of the same user's documents on earlier days
* *organisation rarity* = 1 − max cosine to a calibration reference bank of all users

Weekly aggregation keeps the **extremes**: max and top-3 novelty, the number of documents above the user's own calibration 95th percentile (all hours and off-hours), and an **EVT score**, which is −log₁₀ of the tail probability under a Generalised-Pareto model fitted on calibration documents.

**C6b: dense distributional drift (SemOT).** Debiased Sinkhorn divergence between the week's document cloud and (i) the user's last 4 weeks and (ii) the personality-peer cloud, plus Jensen–Shannon drift of prototype-topic histograms.

`c6_semantic_signal_effects.csv` reports each signal's AUC **over all weeks** and **given activity in that source**. The second number is the content effect beyond volume; report it in the paper.
