# CausalDrift: behavioural drift kinematics and cross-modal Granger attribution for insider threats

Code, configuration and result files for the second paper of this project:

> Srujana Kodumuri and Ramesh Dadi, *Behavioural Drift Kinematics and Cross-Modal Granger Attribution for Explainable Early Warning of Insider Threats* (manuscript in preparation).
>
> SR University, Warangal, India.

The method has three parts:

- **C1 – drift kinematics.** Each user's daily features are compared with an adaptive personal baseline: an exponentially weighted mean and variance (30-day half-life) with a 7-day guard. Days whose mean |z| is above 2.5 are not absorbed into the baseline, and the baseline resets for 14 days after a role change. Deviations are corrected by the same-department median, smoothed at 7 and 28 days, and differentiated into velocity and acceleration.
- **C2 – CausalDrift-Net and CausalDrift-H.** CausalDrift-Net encodes each modality with a shared causal dilated TCN, applies cross-modal multi-head attention at every day, then pools with modality attention and temporal attention. It has detection and 28-day prediction heads. CausalDrift-H is the final detector: CausalDrift-Net rank-fused with gradient boosting chosen on validation users. The open-set variant adds an Isolation Forest.
- **C3 – CMAN attribution.** For each modality, CMAN finds the first day its drift exceeds the benign 99th percentile. It then runs Granger tests (lag 2, α = 0.05) and reports the trigger modality, the drift order and the causal links. These are scored against the CERT answer key.

The data, user-level splits, weekly windows and metrics are identical to the SemDrift-HEW study in the top level of this repository, so every run is paired with that study.

## Layout

```
notebooks/   CausalDrift_v1.2.1.ipynb  - the notebook to run (Kaggle, one GPU); RELEASE / MODE / LOSO_SCENARIOS set by environment variables
             CausalDrift_v1.2_frozen.ipynb - the frozen version that produced the r4.2 and r5.2 standard runs
pipeline/    the same notebook as ordered cells (00_title ... 11_report) and build_notebook.py, which assembles them
results/     raw outputs of the notebook, one folder per experiment (see below)
analysis/    the analysis steps that turn results/ into the paper's tables and figures; run_all.py runs them in order
tables/      the tables used in the manuscript (T_*.csv)
figures/     the eight manuscript figures (fig01-fig08)
```

## Which run produced which result

| Folder | Release | Protocol | Runs |
| --- | --- | --- | --- |
| `results/r4.2` | r4.2 | 5 seeds × 5 user folds, all ablations, primary (modality-level) attribution | 25 |
| `results/r4.2_feature_normalised_attribution` | r4.2 | as above, with feature-normalised attribution (ablation "-feat") | 25 |
| `results/r5.2` | r5.2 | configuration frozen on r4.2, core ablations | 25 |
| `results/loso_r5.2/held_out_scenario_k` | r5.2 | leave-one-scenario-out, scenario k only in test, 3 seeds × 5 folds | 15 each, 60 total |

Each folder contains `results_per_fold.csv`, which holds all detection metrics per method and run. It also contains the attribution, coupling, faithfulness, signature and narrative outputs, and the notebook's own summary tables and figures.

## Reproduce

```bash
pip install -r requirements.txt
# rebuild every table and figure of the manuscript from results/
python paper2-causaldrift/analysis/run_all.py
```

To re-run the experiments, open `notebooks/CausalDrift_v1.2.1.ipynb` on Kaggle with a GPU and the CERT data attached. Set the following environment variables before running:

- `RELEASE` = `r4.2` or `r5.2`
- `MODE` = `standard` or `loso`
- for LOSO runs that would exceed Kaggle's time limit: `LOSO_SCENARIOS` = `1`, `2`, `3` or `4`, one scenario per session

`analysis/diagrams_fig01_fig02.py` draws the architecture and protocol diagrams.

Step 5 of `run_all.py` ends with an error. This happens because the CERT releases contain no role changes in the test periods, so there is nothing to compute; the step's main outputs are still written. The figures produced by `run_all.py` use plain matplotlib styling, so fonts can differ slightly from the files in `figures/`.

## Data

CERT Insider Threat Test Dataset, Carnegie Mellon University (doi:10.1184/R1/12841247). The dataset is not redistributed here.
