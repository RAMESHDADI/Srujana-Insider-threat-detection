MET = ["det_auroc", "det_auprc", "pred_auprc", "det_recall_at_1pct_fpr", "user_detection_rate",
       "user_false_alarm_rate", "mean_lead_days"]
TOP = [FINAL_H, OPEN_H, FINAL, "Hybrid: FINAL without text + GBDT", FINAL_NT,
       "Hybrid: PS-PEW-SemOT (full) + GBDT", PROPOSED, "Isolation Forest (behaviour + semantic drift)"]
order = [m for m in TOP if m in set(res.method)] + sorted(m for m in set(res.method) if m not in TOP)
fmt = lambda g: g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)

# 1) per held-out scenario
per = fmt(res.groupby(["held_out_scenario", "method"])[MET])
per.to_csv(f"{OUT}/LOSO_TABLE_per_scenario.csv")
# 2) macro-average over held-out scenarios (mean of scenario means; sd across scenarios)
sm = res.groupby(["held_out_scenario", "method"])[MET].mean()
macro = (sm.groupby("method").mean().round(3).astype(str) + " ± " +
         sm.groupby("method").std().round(3).astype(str)).loc[order]
macro.to_csv(f"{OUT}/LOSO_TABLE_macro.csv")
macro[["det_auroc", "det_auprc", "det_recall_at_1pct_fpr", "user_detection_rate", "mean_lead_days"]] \
    .to_latex(f"{OUT}/LOSO_TABLE_macro.tex")
# 3) compact matrix: detection AUC-PR and insiders caught, method x held-out scenario
for k in ["det_auprc", "det_auroc", "user_detection_rate"]:
    res.pivot_table(index="method", columns="held_out_scenario", values=k, aggfunc="mean").loc[order] \
        .assign(macro=lambda d: d.mean(1)).round(3).to_csv(f"{OUT}/LOSO_MATRIX_{k}.csv")

# 4) paired Wilcoxon over (held-out scenario x seed x fold) against FINAL hybrid and open-set hybrid
tests = []
for ref_name in [FINAL_H, OPEN_H]:
    ref = res[res.method == ref_name].sort_values(["held_out_scenario", "seed", "fold"])
    for m in order:
        if m == ref_name:
            continue
        o = res[res.method == m].sort_values(["held_out_scenario", "seed", "fold"])
        for k in ["det_auprc", "det_auroc", "det_recall_at_1pct_fpr", "user_detection_rate"]:
            a, b = ref[k].values, o[k].values
            ok = ~(np.isnan(a) | np.isnan(b))
            p = stats.wilcoxon(a[ok], b[ok]).pvalue if ok.sum() >= 5 and np.any(a[ok] != b[ok]) else np.nan
            tests.append(dict(reference=ref_name, compared_with=m, metric=k, reference_mean=np.nanmean(a),
                              other_mean=np.nanmean(b), delta=np.nanmean(a) - np.nanmean(b),
                              wins=int((a[ok] > b[ok]).sum()), n=int(ok.sum()), wilcoxon_p=p))
T = pd.DataFrame(tests)
T.to_csv(f"{OUT}/LOSO_TABLE_wilcoxon.csv", index=False)

# 5) figure: AUC-PR per held-out scenario for the key methods
key = [m for m in [FINAL_H, OPEN_H, "Hybrid: FINAL without text + GBDT", "Baseline: GBDT (raw behaviour)",
                   "Baseline: GBDT (raw + semantic drift)", "Isolation Forest (behaviour + semantic drift)",
                   "Baseline: IsolationForest (behaviour)"] if m in set(res.method)]
M = res.pivot_table(index="held_out_scenario", columns="method", values="det_auprc", aggfunc="mean")[key]
E = res.pivot_table(index="held_out_scenario", columns="method", values="det_auprc", aggfunc="std")[key]
ax = M.plot.bar(yerr=E, figsize=(13, 5), rot=0, capsize=2)
ax.set(xlabel="held-out (unseen) scenario", ylabel="detection AUC-PR", title=f"Leave-one-scenario-out on {RELEASE}")
ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/LOSO_FIG_auprc.png", dpi=200); plt.show()

pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 50)
print("MACRO-AVERAGE OVER UNSEEN SCENARIOS\n", macro[["det_auroc", "det_auprc", "det_recall_at_1pct_fpr", "user_detection_rate"]])
print("\nAUC-PR per held-out scenario\n", pd.read_csv(f"{OUT}/LOSO_MATRIX_det_auprc.csv", index_col=0))
print("\nWILCOXON (AUC-PR)\n", T[T.metric == "det_auprc"][["reference", "compared_with", "reference_mean", "other_mean",
                                                            "wins", "n", "wilcoxon_p"]].round(4).to_string(index=False))
print(f"\nAll outputs in {OUT}:", sorted(os.listdir(OUT)))
print(f"total runtime {(time.time() - T0) / 60:.1f} min")
