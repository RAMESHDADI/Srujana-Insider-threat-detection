# Leave-One-Scenario-Out (LOSO): does SemDrift-HEW detect insider attack types it has never seen?

**Why:** on CERT r6.2 every scenario has exactly one insider, so each test insider is an unseen attack type, and supervised detection failed. This notebook measures that properly on **r5.2**, which has 4 scenarios and about 25–30 insiders each.

**Protocol:**
* For each held-out scenario *s*, **all** insiders of *s* are removed from training and validation.
* The model trains on the other scenarios plus benign users, and is tested on the insiders of *s* plus a held-out fold of benign users.
* 5 benign folds × 3 seeds = 15 runs per held-out scenario. Thresholds are set at 1 % FPR on benign validation users.
* The model configuration is identical to the main paper (no tuning).

| Method | Role |
|---|---|
| **SemDrift-HEW hybrid (FINAL)** | the paper's final model, unchanged |
| **Open-set hybrid (pre-specified)** | FINAL hybrid rank-averaged 50/50 with an unsupervised Isolation Forest on the same behaviour and semantic-drift features. Needs no examples of the new attack type |
| FINAL Transformer / FINAL without text | is text useful for *unseen* attacks? |
| PS-PEW-SemOT (full) + its hybrid | the full personality model |
| GBDT raw / GBDT raw + semantic drift / Isolation Forest (raw) | baselines |

Output: `LOSO_TABLE_*.csv` files (per held-out scenario and macro-average), plus Wilcoxon tests of FINAL and the open-set hybrid against the others. Use these in the paper's *generalisation to unseen attacks* section.
