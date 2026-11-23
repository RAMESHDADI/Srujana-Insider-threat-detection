METRICS = ["det_auroc", "det_auprc", "pred_auroc", "pred_auprc", "det_recall_at_1pct_fpr", "window_fpr",
           "user_detection_rate", "user_false_alarm_rate", "mean_lead_days", "pct_insiders_flagged_>=1wk_early"]

def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if not np.isnan(v)])
    if len(x) < 2:
        return np.nan, np.nan
    b = np.random.default_rng(seed).choice(x, (n, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))

# ---- main table ---------------------------------------------------------------
g = res.groupby("method")[METRICS]
mean, std = g.mean(), g.std()
TOP = [FINAL_H, FINAL, HYBRID, PROPOSED]
order = [m for m in TOP if m in mean.index] + sorted([m for m in mean.index if m not in TOP])
summary = (mean.round(4).astype(str) + " ± " + std.round(4).astype(str)).loc[order]
summary.to_csv(f"{OUT}/TABLE_main_results.csv")
summary[["det_auroc", "det_auprc", "pred_auroc", "pred_auprc", "user_detection_rate", "mean_lead_days"]] \
    .to_latex(f"{OUT}/TABLE_main_results.tex")
ci = pd.DataFrame({m: {k: boot_ci(res.loc[res.method == m, k]) for k in ["det_auprc", "pred_auprc"]}
                   for m in order}).T
ci.to_csv(f"{OUT}/TABLE_bootstrap_ci.csv")

# ---- significance: Wilcoxon signed-rank (paired over seed x fold) ---------------
prop = res[res.method == PROPOSED].sort_values(["seed", "fold"])
tests = []
for m in [x for x in order if x != PROPOSED]:
    other = res[res.method == m].sort_values(["seed", "fold"])
    for k in ["det_auprc", "pred_auprc", "det_auroc"]:
        a, b = prop[k].values, other[k].values
        ok = ~(np.isnan(a) | np.isnan(b))
        p = stats.wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
        tests.append(dict(compared_with=m, metric=k, proposed=np.nanmean(a), other=np.nanmean(b),
                          delta=np.nanmean(a) - np.nanmean(b), wilcoxon_p=p))
pd.DataFrame(tests).to_csv(f"{OUT}/TABLE_wilcoxon.csv", index=False)

# ---- significance against the FINAL model (hybrid) + hybrid-level ablation table ------------------
tests_h = []
REF = FINAL_H if FINAL_H in set(res.method) else HYBRID
if REF in set(res.method):
    ref = res[res.method == REF].sort_values(["seed", "fold"])
    for m in [x for x in order if x != REF]:
        other = res[res.method == m].sort_values(["seed", "fold"])
        for k in ["det_auprc", "det_auroc", "pred_auprc", "det_recall_at_1pct_fpr", "user_detection_rate"]:
            a, b = ref[k].values, other[k].values
            if len(a) != len(b):
                continue
            ok = ~(np.isnan(a) | np.isnan(b))
            p = stats.wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
            tests_h.append(dict(compared_with=m, metric=k, hybrid=np.nanmean(a), other=np.nanmean(b),
                                delta=np.nanmean(a) - np.nanmean(b), wins=int((a[ok] > b[ok]).sum()),
                                n=int(ok.sum()), wilcoxon_p=p))
    pd.DataFrame(tests_h).to_csv(f"{OUT}/TABLE_wilcoxon_vs_FINAL.csv", index=False)
    hyb = [m for m in order if m in (FINAL_H, HYBRID) or m.startswith("HYBRID |")]
    (mean.loc[hyb].round(4).astype(str) + " ± " + std.loc[hyb].round(4).astype(str))[
        ["det_auroc", "det_auprc", "pred_auprc", "det_recall_at_1pct_fpr", "user_detection_rate", "mean_lead_days"]
    ].to_csv(f"{OUT}/TABLE_hybrid_ablations.csv")

# ---- per-scenario detection (proposed) -----------------------------------------
sc_rows = []
for model_name, P in [(FINAL, preds), (FINAL_H, hpreds)]:
  if P is None:
    continue
  P["scenario"] = P["user"].map(lambda u: scenario_of.get(u, 0) if u in insiders_wk else 0)
  for s in sorted(set(P.scenario) - {0}):
    q = P[(P.scenario == s) | (P.scenario == 0)]
    for seed_, q2 in q.groupby("seed"):
        sc_rows.append(dict(model=model_name, scenario=s, seed=seed_, n_insiders=q2[q2.scenario == s].user.nunique(),
                            det_auprc=safe_auc(q2.y_det, q2.p_det, average_precision_score),
                            det_auroc=safe_auc(q2.y_det, q2.p_det, roc_auc_score),
                            user_detection_rate=q2[q2.scenario == s].groupby("user").apply(
                                lambda d: (np.maximum(d.p_det, d.p_pred) > d.thr).any()).mean()))
if sc_rows:
    pd.DataFrame(sc_rows).groupby(["model", "scenario"]).mean(numeric_only=True).drop(columns="seed").round(4) \
        .to_csv(f"{OUT}/TABLE_per_scenario.csv")

# ---- explainability: gate = reliance on behaviour (1) vs semantics (0) -----------
preds["group"] = np.where(preds.y_det == 1, "malicious week",
                          np.where(preds.user.isin(list(insiders_wk)), "insider, other week", "benign user"))
gate_tab = preds.groupby("group")["gate_behaviour"].describe()[["mean", "std", "25%", "50%", "75%"]]
gate_tab.to_csv(f"{OUT}/TABLE_gate_semantic_reliance.csv")

# ---- figures ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(14, 10))
for key, sc, mk, lab in [("y_det", "p_det", None, "Detection (current week)"),
                         ("y_pred", "p_pred", "m_pred", f"Prediction (onset in 1-{HORIZON} wks)")]:
    q = preds if mk is None else preds[preds[mk] == 1]
    if q[key].sum() > 0:
        pr, rc, _ = precision_recall_curve(q[key], q[sc])
        ax[0, 0].plot(rc, pr, label=f"{lab}  AP={average_precision_score(q[key], q[sc]):.3f}")
ax[0, 0].set(xlabel="Recall", ylabel="Precision", title="Final Transformer: pooled precision-recall"); ax[0, 0].legend()
L = pd.read_csv(f"{OUT}/lead_times.csv")
if len(L):
    ax[0, 1].hist(L.lead_weeks * 7, bins=np.arange(-50, 36, 7), edgecolor="k")
ax[0, 1].axvline(0, color="r", ls="--"); ax[0, 1].set(xlabel="days before onset (negative = after)",
                                                         ylabel="# insiders", title="Early-warning lead time")
m = mean["det_auprc"].loc[order][::-1]
ax[1, 0].barh(m.index, m.values, xerr=std["det_auprc"].loc[order][::-1].values,
              color=["C3" if i == FINAL_H else ("C1" if i in (HYBRID, FINAL) else "C0") for i in m.index])
ax[1, 0].set(xlabel="Detection AUC-PR (mean ± sd)", title="Proposed vs ablations vs baselines")
for grp_, d in preds.groupby("group"):
    ax[1, 1].hist(d.gate_behaviour.dropna(), bins=30, alpha=0.5, density=True, label=grp_)
ax[1, 1].set(xlabel="gate (1 = behaviour stream, 0 = semantic stream)", title="C7 fusion gate"); ax[1, 1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/FIG_results.png", dpi=200); plt.show()

pd.set_option("display.width", 200)
print("MAIN RESULTS\n", summary[["det_auprc", "pred_auprc", "det_auroc", "user_detection_rate", "mean_lead_days"]])
print(f"\nWILCOXON ({REF} vs ...)\n", pd.DataFrame(tests_h).query("metric=='det_auprc'").round(4).to_string(index=False) if tests_h else "")
print("\nGATE\n", gate_tab.round(3))
print(f"\nAll outputs in {OUT}:", sorted(os.listdir(OUT)))
print(f"total runtime {(time.time() - T0) / 60:.1f} min")
