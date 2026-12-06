def _load(name):
    fs = [f"{d}/{name}" for d in [OUT] + MERGE_DIRS if os.path.exists(f"{d}/{name}")]
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).drop_duplicates() if fs else pd.DataFrame()


res = _load("results_per_fold.csv")
KEYS = ["held_out_scenario", "seed", "fold"] if "held_out_scenario" in res else ["seed", "fold"]
METRICS = ["det_auroc", "det_auprc", "pred_auroc", "pred_auprc", "det_recall_at_1pct_fpr", "user_detection_rate",
           "user_false_alarm_rate", "mean_lead_days", "pct_insiders_flagged_>=1wk_early", "det_auprc_daily",
           "pred_auprc_daily", "mean_lead_days_daily"]
METRICS = [m for m in METRICS if m in res]
res = res.drop_duplicates(KEYS + ["method"], keep="last")
print(f"runs: {res.groupby(KEYS).ngroups} | methods: {res.method.nunique()}")

agg = res.groupby("method")[METRICS].agg(["mean", "std"])
tab = pd.DataFrame({m: agg[(m, "mean")].map("{:.3f}".format) + " ± " + agg[(m, "std")].map("{:.3f}".format) for m in METRICS})
tab["n_runs"] = res.groupby("method").size()
tab = tab.loc[agg[("det_auprc", "mean")].sort_values(ascending=False).index]
tab.to_csv(f"{OUT}/TABLE_main_results.csv")
print(tab[["det_auroc", "det_auprc", "pred_auprc", "det_recall_at_1pct_fpr", "user_detection_rate", "mean_lead_days_daily"]]
      .to_string())


def wilcoxon_table(A, B, label, metrics, keys):
    m = A.merge(B, on=keys, suffixes=("_a", "_b"))
    out = []
    for k in metrics:
        a, b = m[f"{k}_a"].values, m[f"{k}_b"].values
        ok = ~(np.isnan(a) | np.isnan(b))
        a, b = a[ok], b[ok]
        if len(a) < (2 if QUICK_RUN else 5):
            continue
        d = a - b
        p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
        out.append(dict(comparison=label, metric=k, n_pairs=len(a), mean_a=a.mean(), mean_b=b.mean(),
                        mean_diff=d.mean(), wins_a=int((d > 0).sum()), p_wilcoxon=p))
    return out


fin = res[res.method == FINAL_H]
W_rows = []
for meth in res.method.unique():
    if meth != FINAL_H:
        W_rows += wilcoxon_table(fin, res[res.method == meth], f"FINAL vs {meth}", METRICS, KEYS)
wt = pd.DataFrame(W_rows, columns=["comparison", "metric", "n_pairs", "mean_a", "mean_b", "mean_diff", "wins_a", "p_wilcoxon"])
wt.to_csv(f"{OUT}/TABLE_wilcoxon_vs_FINAL.csv", index=False)
base_names = [m for m in res.method.unique() if m.startswith("Baseline") or m.startswith("Hybrid baseline")]
if base_names:
    best = max(base_names, key=lambda m: res[res.method == m].det_auprc.mean())
    print(f"\nstrongest baseline: {best}")
    print(wt[wt.comparison == f"FINAL vs {best}"][["metric", "mean_a", "mean_b", "mean_diff", "wins_a", "n_pairs", "p_wilcoxon"]]
          .round(4).to_string(index=False))

# ---------- run-by-run comparison with Paper 1 (same folds) ----------
try:
    p1 = pd.read_csv(P1_URL)
    p1 = p1[p1.method == P1_FINAL]
    common = [m for m in ["det_auroc", "det_auprc", "pred_auroc", "pred_auprc", "det_recall_at_1pct_fpr",
                          "user_detection_rate", "user_false_alarm_rate", "mean_lead_days",
                          "pct_insiders_flagged_>=1wk_early"] if m in p1 and m in fin]
    vs1 = pd.DataFrame(wilcoxon_table(fin, p1, "Paper 2 FINAL vs Paper 1 SemDrift-HEW", common, KEYS),
                       columns=["comparison", "metric", "n_pairs", "mean_a", "mean_b", "mean_diff", "wins_a", "p_wilcoxon"])
    vs1.to_csv(f"{OUT}/TABLE_vs_Paper1.csv", index=False)
    print("\nPaper 2 vs Paper 1 (paired runs, identical users):")
    print(vs1[["metric", "mean_a", "mean_b", "mean_diff", "wins_a", "n_pairs", "p_wilcoxon"]].round(4).to_string(index=False))
except Exception as e:
    print("Paper 1 comparison skipped:", type(e).__name__, e)

# ---------- bootstrap CIs of the final model ----------
rng = np.random.default_rng(0)
ci = []
for meth in [FINAL_H, NET]:
    f = res[res.method == meth]
    for k in METRICS:
        v = f[k].dropna().values
        if len(v) > 1:
            bs = [rng.choice(v, len(v)).mean() for _ in range(2000)]
            ci.append(dict(method=meth, metric=k, mean=v.mean(), ci_low=np.quantile(bs, 0.025), ci_high=np.quantile(bs, 0.975)))
pd.DataFrame(ci).to_csv(f"{OUT}/TABLE_bootstrap_ci.csv", index=False)

if "held_out_scenario" in res:
    res.groupby(["held_out_scenario", "method"])[METRICS].mean().round(3).to_csv(f"{OUT}/TABLE_loso_per_scenario.csv")

# ---------- attribution ----------
att = _load("attribution.csv")
if len(att):
    am = [c for c in ["trigger_acc", "kendall_tau", "edge_f1", "involved_jaccard"] if c in att]
    ta = att.groupby(["window", "explainer"])[am].mean().round(3)
    ta["n_insider_windows"] = att.groupby(["window", "explainer"]).size()
    ta.to_csv(f"{OUT}/TABLE_attribution.csv")
    print("\nAttribution vs answer key:\n", ta.to_string())
    att.groupby(["window", "explainer", "scenario"])[am].mean().round(3).to_csv(f"{OUT}/TABLE_attribution_per_scenario.csv")
    per_run = att.groupby(KEYS + ["window", "explainer"])[am].mean().reset_index()
    aw = []
    for wname in per_run.window.unique():
        c = per_run[(per_run.window == wname) & (per_run.explainer == "CMAN")]
        for e in per_run.explainer.unique():
            if e != "CMAN":
                aw += [dict(window=wname, **r) for r in wilcoxon_table(c, per_run[(per_run.window == wname) & (per_run.explainer == e)],
                                                                    f"CMAN vs {e}", am, KEYS)]
    pd.DataFrame(aw).to_csv(f"{OUT}/TABLE_attribution_wilcoxon.csv", index=False)

cp = _load("coupling.csv")
if len(cp) and cp.mal.nunique() == 2:
    if "variant" not in cp:
        cp["variant"] = "primary"
    rows_c = []
    for k, g in cp.groupby(KEYS + ["variant"]):
        if g.mal.nunique() == 2:
            rows_c.append(dict(zip(KEYS + ["variant"], k),
                               auc_coupling=roc_auc_score(g.mal, g.coupling), auc_n_drifting=roc_auc_score(g.mal, g.n_drifting),
                               auc_drift_sum=roc_auc_score(g.mal, g.drift_sum), n_mal=int(g.mal.sum()), n_ben=int((g.mal == 0).sum())))
    ct = pd.DataFrame(rows_c)
    ct.to_csv(f"{OUT}/TABLE_coupling_per_run.csv", index=False)
    for v, c in ct.groupby("variant"):
        if len(c) >= (2 if QUICK_RUN else 5):
            print(f"\ncoordinated vs coincidental bursts [{v}]: AUC coupling={c.auc_coupling.mean():.3f}, "
                  f"AUC #drifting modalities={c.auc_n_drifting.mean():.3f}, AUC drift magnitude={c.auc_drift_sum.mean():.3f}; "
                  f"coupling > count in {(c.auc_coupling > c.auc_n_drifting).sum()}/{len(c)} runs, "
                  f"Wilcoxon p={stats.wilcoxon(c.auc_coupling, c.auc_n_drifting).pvalue:.4f}")

fa = _load("faithfulness.csv")
if len(fa) >= (2 if QUICK_RUN else 5):
    print(f"\nfaithfulness: mean drop when masking trigger={fa.drop_trigger.mean():.3f}, other modalities="
          f"{fa.drop_others_mean.mean():.3f}, trigger largest in {100 * fa.trigger_largest.mean():.0f}% "
          f"(Wilcoxon p={stats.wilcoxon(fa.drop_trigger, fa.drop_others_mean).pvalue:.4f})")
    if "drop_trigger_pred" in fa:
        print(f"faithfulness (early-warning score): trigger={fa.drop_trigger_pred.mean():.3f}, others={fa.drop_others_pred.mean():.3f}, "
              f"trigger largest in {100 * fa.trigger_largest_pred.mean():.0f}% (Wilcoxon p={stats.wilcoxon(fa.drop_trigger_pred, fa.drop_others_pred).pvalue:.4f})")
    fa.describe().to_csv(f"{OUT}/TABLE_faithfulness.csv")

sg = _load("signatures.csv")
if len(sg):
    sg["match"] = (sg.nearest_scenario == sg.true_scenario).astype(float)
    sg.groupby("true_scenario")[["match", "margin"]].mean().round(3).to_csv(f"{OUT}/TABLE_signatures.csv")
    print(f"\ndrift-signature library: nearest-signature scenario accuracy={sg.match.mean():.3f}, mean margin={sg.margin.mean():.3f}")

rc = _load("role_change.csv")
if len(rc):
    rc.groupby("method")[["n_weeks_after", "fpr_after_role_change", "fpr_other_weeks"]].mean().round(4) \
      .to_csv(f"{OUT}/TABLE_role_change_false_alarms.csv")
    print("\nfalse alarms after LDAP role changes:\n", rc.groupby("method")[["fpr_after_role_change", "fpr_other_weeks"]].mean().round(4))

# ---------- figures ----------
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
order = agg[("det_auprc", "mean")].sort_values().index
fig, axs = plt.subplots(1, 3, figsize=(10, 0.28 * len(order) + 1.2), sharey=True)
for ax, k in zip(axs, ["det_auprc", "det_recall_at_1pct_fpr", "user_detection_rate"]):
    ax.barh(range(len(order)), agg.loc[order, (k, "mean")], xerr=agg.loc[order, (k, "std")],
            color=["#1F6FD0" if m == FINAL_H else "#9A9A9A" for m in order], error_kw=dict(lw=0.6))
    ax.set_title(k); ax.set_xlim(0, 1.05)
axs[0].set_yticks(range(len(order))); axs[0].set_yticklabels(order, fontsize=6.5)
fig.savefig(f"{OUT}/FIG_main_results.png"); plt.close(fig)

if len(att):
    fig, axs = plt.subplots(1, 4, figsize=(10, 2.4))
    for ax, k in zip(axs, [c for c in ["trigger_acc", "kendall_tau", "edge_f1", "involved_jaccard"] if c in att]):
        t = att.groupby(["window", "explainer"])[k].mean().unstack(0)
        t.plot.bar(ax=ax, legend=(k == "trigger_acc"), width=0.75)
        ax.set_title(k); ax.set_xlabel("")
    fig.savefig(f"{OUT}/FIG_attribution.png"); plt.close(fig)

# example: modality drift trajectories of one detected test insider
nar = _load("narratives.csv")
if len(nar) and nar.lead_days.notna().any():
    u = nar.dropna(subset=["lead_days"]).iloc[0].user
    r = np.flatnonzero(U_d == u)
    dn = dd["dayn"].values[r] - onset_d[u]
    sel = (dn >= -90) & (dn <= end_d[u] - onset_d[u] + 14)
    fig, ax = plt.subplots(figsize=(7, 2.6))
    A_u = drift_mod(r, mod_thresholds(np.flatnonzero(~is_ins_d)))
    for j, m in enumerate(MODS):
        ax.plot(dn[sel], A_u[sel, j], lw=0.9, label=m)
    ax.axhline(1.0, color="grey", lw=0.6, ls=":")
    ax.axvline(0, color="k", ls="--", lw=0.8); ax.text(0.5, ax.get_ylim()[1] * 0.92, "onset", fontsize=7)
    ax.set_xlabel("days relative to attack onset"); ax.set_ylabel("modality drift (× normal range)")
    ax.set_title(f"Scenario {scenario_of.get(u)} — " + nar[nar.user == u].iloc[0].text[:120] + "...", fontsize=6.5)
    ax.legend(fontsize=6.5, ncol=5, frameon=False)
    fig.savefig(f"{OUT}/FIG_example_trajectory.png"); plt.close(fig)

shutil_ok = True
import shutil
shutil.make_archive(f"{WORK}/results_P2_{TAG}", "zip", OUT)
print(f"\nall results in {OUT} and {WORK}/results_P2_{TAG}.zip  ({(time.time() - T0) / 60:.1f} min)")
