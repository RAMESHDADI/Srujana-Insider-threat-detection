# PS-PEW-SemOT: Personality-Stratified Early Warning with Persona-Contrastive Sparse Semantic Novelty and Optimal-Transport Drift for Proactive Insider-Threat Prediction

**Single self-contained Kaggle notebook (GPU + Internet ON).**

### Novel contributions (each one is ablated in Section 9)
| ID | Component | Idea |
|---|---|---|
| **C1** | Personality peer groups | Gaussian-mixture clustering of OCEAN traits (K chosen by BIC); replaces role or global baselines |
| **C2** | Peer-contextualised deviation | Weekly robust z-score of every behaviour vs. same-personality peers in the same week |
| **C3** | Personality–behaviour mismatch | A trait→behaviour regressor; the standardised residual is a risk signal |
| **C4** | Bidirectional trait inference | Behaviour→trait regressor fills in OCEAN for users without psychometrics (30 % / 50 % missing test) |
| **C5** | **PCDA**: Persona-Contrastive Domain Adaptation | The sentence encoder is fine-tuned **without labels** on the first 90 days of enterprise text. It combines SimCSE (dropout views) with a *persona* objective: two documents by the same user in the same week are positives, and other users are negatives. The embedding space learns each person's normal semantic habits |
| **C6a** | **Sparse persona novelty + extreme-value (EVT) scoring** | Every document is scored against the user's own semantic history (persona novelty) and the organisation's (rarity). Weekly aggregation keeps the *extremes*: top-k, exceedances of the user's own threshold, off-hours exceedances, and a Generalised-Pareto tail probability. Built for sparse malicious text that averages hide; web pages are restricted to first visits of a domain |
| **C6b** | **SemOT**: dense distributional drift | Each user-week is a *cloud* of document embeddings. Debiased **Sinkhorn divergence** against the user's last 4 weeks and the personality-peer cloud, plus Jensen–Shannon drift of prototype-topic histograms. The ablation compares sparse vs dense semantic modelling |
| **C7** | Dual-stream trait-FiLM Transformer | Separate behaviour and semantic streams, both modulated by personality (FiLM), with **bidirectional cross-attention** and a learned **gate** (how much each alert relies on text). Multi-task heads: *detection* (this week) and *prediction* (onset in the next 1–4 weeks) |

**Final model (fixed after r4.2 development, confirmed on r5.2): SemDrift-HEW hybrid.**
* Behaviour stream: raw counts, same-week peer deviation and self-history deviation
* Semantic stream: dense semantic drift (C6b) from a general-purpose sentence encoder
* Dual-stream Transformer, rank-averaged with a gradient-boosting model chosen on validation users

The personality components (C1–C4, C7-FiLM) and persona adaptation (C5) are kept as **tested hypotheses**. On CERT r4.2 they did not improve the final model, and the notebook reports that rigorously.

**Protocol:** official CERT answer key only · 5-fold **user-level** stratified CV × 5 seeds (25 paired runs) · inner validation users for early stopping and the alert threshold (1 % FPR) · AUC-ROC/AUC-PR, recall @ 1 % FPR, user-level detection / false-alarm rate, lead time · Wilcoxon tests, bootstrap CIs, per-scenario results, permutation importance, gate/attention explainability.

**Run order:** edit **Section 1 (config)** if needed, then *Run All*. Set `QUICK_RUN = True` the first time (about 1 h); then set it to `False` for the full paper run.
