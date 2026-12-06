# Paper 2 (v1.2.1, frozen method) — CausalDrift: Multi-Scale Behavioural Drift Kinematics and Cross-Modal Causal Attribution for Explainable Insider-Threat Early Warning

**Objectives 2 and 4 of the thesis.** One notebook, one GPU, internet ON.

| Component | What it does |
| --- | --- |
| **C1 Drift kinematics** | Daily, strictly causal deviation of every behaviour feature from the user's own adaptive baseline, at 1-, 7- and 28-day scales, with **velocity** and **acceleration** of the drift. The baseline freezes while a user is drifting, re-adapts quickly after an LDAP role change, and is corrected for department-wide shifts, so legitimate organisational change is not mistaken for malicious drift. |
| **C2 CausalDrift-Net** | Multi-scale temporal convolutional network per modality (logon, device, file, email, web) with cross-modal attention; detection head (is today malicious?) and early-warning head (attack within 28 days?). Rank-fused with gradient boosting on the same kinematic features (CausalDrift-H). A pre-incident **drift-signature library** is built from training insiders. |
| **C3 Cross-modal causal attribution** | For every alert: which modality drifted first (trigger), the cascade between modalities (temporal precedence + Granger causality), a written threat narrative, and a coordinated-vs-coincidental test. Attribution is **scored against the true event order in the CERT answer key**, and checked for faithfulness by masking. |

**Protocol (identical to Paper 1, so results are paired):** user-level 5-fold × 5-seed splits on CERT r4.2 (development) and r5.2 (confirmation); validation users only for early stopping, model choice and the 1 % false-positive threshold; weekly metrics computed exactly as in Paper 1; leave-one-scenario-out mode for unseen attacks; Wilcoxon tests against the strongest baseline and against Paper 1's SemDrift-HEW on the same folds.

### How to run on Kaggle
1. **Settings:** Accelerator = GPU, Internet = On.
2. In the configuration cell, set `RELEASE` and `MODE`:
   * run 1: `RELEASE = "r4.2"`, `MODE = "standard"` (development)
   * run 2: `RELEASE = "r5.2"`, `MODE = "standard"` (confirmation)
   * run 3: `RELEASE = "r5.2"`, `MODE = "loso"` (unseen attack types)
3. Use **Save Version → Save & Run All (Commit)** so the run continues in the background and its output is kept.
4. **If a run would exceed Kaggle's time limit**, split the seeds: in one version set the default of `SEEDS` to `"0,1,2"`, in another `"3,4"` (the two systems can run in parallel). Then open a new session, attach both outputs (*Add Data → Notebook Output*), set `REPORT_ONLY = True` and `MERGE_DIRS` to the two `results_P2_...` folders, and run all: it rebuilds every table and figure from the merged runs.
5. Every run prints its duration and an estimate of the time left. A quick sanity check takes about 15 minutes with `QUICK_RUN = True`.

Results: `/kaggle/working/results_P2_<release>_<mode>.zip` — download it and send it back for the paper.
