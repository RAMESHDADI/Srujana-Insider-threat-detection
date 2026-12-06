## 10. Experiment
**Standard mode** uses Paper 1's exact user folds (same users, same seeds, same validation users), so every run can be paired with the corresponding Paper 1 run. **LOSO mode** holds out every insider of one scenario at a time (Paper 1's LOSO design). Results are saved after every run; with `RESUME=True` finished runs are skipped after a restart.

Methods: CausalDrift-Net, **CausalDrift-H (final, pre-specified)**, its open-set variant, seven ablations, and nine baselines. For the final network, every run also scores the attribution explainers, the coordinated-vs-coincidental test, faithfulness, the drift-signature library and false alarms after LDAP role changes.
