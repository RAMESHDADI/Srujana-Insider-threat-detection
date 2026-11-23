import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import precision_recall_curve, average_precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "out")
os.makedirs(OUT, exist_ok=True)
R4 = os.path.join(ROOT, "results", "r4.2")
R5 = os.path.join(ROOT, "results", "r5.2")
LO = os.path.join(ROOT, "results", "loso_r5.2")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
ACC, GREY, DARK, GOOD = "#1f6fd1", "#9a9a9a", "#333333", "#1f6fd1"
FINAL_H = "SemDrift-HEW hybrid (FINAL MODEL)"
names = {FINAL_H: "SemDrift-HEW (hybrid)", "SemDrift-HEW Transformer (final, lean)": "SemDrift-HEW (Transformer)",
         "PS-PEW-SemOT + GBDT hybrid (proposed-H)": "Full model (hybrid)",
         "Baseline: GBDT (raw behaviour)": "GBDT raw", "Baseline: GBDT (raw + semantic drift)": "GBDT raw+SemDrift",
         "Baseline: GBDT (all proposed features)": "GBDT all features",
         "Baseline: IsolationForest (behaviour)": "Isolation Forest"}
r4 = pd.read_csv(f"{R4}/results_per_fold.csv"); r5 = pd.read_csv(f"{R5}/results_per_fold.csv")


def box(ax, x, y, w, h, title, lines=(), main=False, fs=7.6, tdy=0.028, ldy=0.03, l0=0.062):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=(ACC if main else "white"), alpha=1 if not main else 0.12,
                                ec=(ACC if main else DARK), lw=1.6 if main else 0.9))
    if main:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015",
                                    fc="none", ec=ACC, lw=1.6))
    ax.text(x + w / 2, y + h - tdy, title, ha="center", va="top", fontsize=fs + 0.8, fontweight="bold", color=DARK)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, y + h - l0 - i * ldy, l, ha="center", va="top", fontsize=fs, color=DARK)


def arrow(ax, x0, y0, x1, y1, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.9, ls=ls, shrinkA=0, shrinkB=0))


# Figures 1 and 2 (architecture and protocol diagrams) are drawn by make_diagrams.py.

# ---------- Fig 3 main results bars ----------
meth = [FINAL_H, "SemDrift-HEW Transformer (final, lean)", "Baseline: GBDT (raw behaviour)",
        "Baseline: GBDT (raw + semantic drift)", "Baseline: GBDT (all proposed features)", "Baseline: IsolationForest (behaviour)"]
mets = [("det_auprc", "Detection AUC-PR"), ("det_recall_at_1pct_fpr", "Recall @ 1% FPR"), ("user_detection_rate", "Insiders detected")]
fig, axs = plt.subplots(2, 3, figsize=(7.4, 4.8), sharey="col")
for row, (rel, r) in enumerate([("r4.2 (development)", r4), ("r5.2 (confirmation)", r5)]):
    for col, (m, lab) in enumerate(mets):
        ax = axs[row, col]
        mu = [r.loc[r.method == x, m].mean() for x in meth]; sd = [r.loc[r.method == x, m].std() for x in meth]
        cols = [ACC] + [GREY] * (len(meth) - 1)
        ax.barh(range(len(meth))[::-1], mu, xerr=sd, color=cols, ecolor="#666666", capsize=2, height=0.65)
        for i, (v, e_) in enumerate(zip(mu, sd)):
            ax.text(v + e_ + 0.03, len(meth) - 1 - i, f"{v:.3f}", va="center", fontsize=6.8)
        ax.set_xlim(0, 1.32); ax.set_yticks(range(len(meth))[::-1])
        ax.set_yticklabels([names[x] for x in meth] if col == 0 else [], fontsize=7.5)
        if row == 0: ax.set_title(lab, fontsize=9)
        if col == 0: ax.set_ylabel(rel, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig03_main_results.png"); plt.close(fig)

# ---------- Fig 4 paired runs ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
for ax, (rel, r) in zip(axs, [("r4.2", r4), ("r5.2", r5)]):
    a = r[r.method == FINAL_H].sort_values(["seed", "fold"]).det_auprc.values
    b = r[r.method == "Baseline: GBDT (raw behaviour)"].sort_values(["seed", "fold"]).det_auprc.values
    ax.scatter(b, a, s=18, color=ACC, alpha=0.85, edgecolor="white", lw=0.4)
    ax.plot([0, 1], [0, 1], color="#888888", lw=0.8, ls="--")
    ax.set_xlim(0.1, 1); ax.set_ylim(0.1, 1); ax.set_aspect("equal")
    ax.set_xlabel("GBDT raw behaviour, AUC-PR"); ax.set_ylabel("SemDrift-HEW, AUC-PR")
    ax.set_title(f"{rel}: hybrid wins {int((a > b).sum())} of {len(a)} runs", fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig04_paired_runs.png"); plt.close(fig)

# ---------- Fig 5 PR curves ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6))
for ax, (rel, p) in zip(axs, [("r4.2", R4), ("r5.2", R5)]):
    h = pd.read_csv(f"{p}/FINAL_hybrid_test_predictions.csv.gz")
    for key, sc, mk, lab, c in [("y_det", "p_det", None, "Detection", ACC), ("y_pred", "p_pred", "m_pred", "Prediction (≤ 4 weeks ahead)", DARK)]:
        q = h if mk is None else h[h[mk] == 1]
        pr, rc, _ = precision_recall_curve(q[key], q[sc])
        ax.plot(rc, pr, color=c, lw=1.2, label=f"{lab}, pooled AP = {average_precision_score(q[key], q[sc]):.3f}")
        ax.axhline(q[key].mean(), color=c, lw=0.6, ls=":")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_ylim(0, 1.02); ax.set_title(f"SemDrift-HEW hybrid, {rel}", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
fig.tight_layout(); fig.savefig(f"{OUT}/fig05_pr_curves.png"); plt.close(fig)

# ---------- Fig 6 ablation deltas ----------
abl = {"HYBRID | abl C6b: no dense OT drift": "No dense semantic drift", "HYBRID | abl C6: no text at all": "No text at all",
       "HYBRID | abl C1: role peers": "Role peers instead of personality", "HYBRID | abl: no self-history": "No self-history",
       "HYBRID | abl C6a: no sparse EVT novelty": "No sparse novelty", "HYBRID | abl C1: global peers": "Global peers instead of personality",
       "HYBRID | abl C7: early-concat fusion": "Early concatenation fusion", "HYBRID | abl C3: no trait mismatch": "No trait mismatch",
       "HYBRID | abl C2: no peer deviation": "No peer deviation", "HYBRID | abl C7: no FiLM (traits concat)": "No FiLM",
       "HYBRID | abl C5: frozen encoder (no PCDA)": "Frozen encoder (no PCDA)", "HYBRID | abl C7: no personality input": "No personality input"}
base = {"r4.2": r4[r4.method == "PS-PEW-SemOT + GBDT hybrid (proposed-H)"].det_auprc.mean(),
        "r5.2": r5[r5.method == "PS-PEW-SemOT + GBDT hybrid (proposed-H)"].det_auprc.mean()}
d = pd.DataFrame([dict(k=k, lab=v, d4=r4[r4.method == k].det_auprc.mean() - base["r4.2"],
                       d5=r5[r5.method == k].det_auprc.mean() - base["r5.2"]) for k, v in abl.items()])
d["m"] = (d.d4 + d.d5) / 2; d = d.sort_values("m", ascending=False).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7.0, 4.2))
for i, rw in d.iterrows():
    c = ACC if "text" in rw.lab or "semantic" in rw.lab else GREY
    ax.plot([rw.d4, rw.d5], [i, i], color=c, lw=1.2)
    ax.scatter(rw.d4, i, color=c, s=30, zorder=3); ax.scatter(rw.d5, i, facecolor="white", edgecolor=c, s=30, zorder=3, lw=1.2)
ax.axvline(0, color="#444444", lw=0.8)
ax.set_yticks(range(len(d))); ax.set_yticklabels(d.lab, fontsize=8)
ax.set_xlabel("Change in detection AUC-PR versus the full hybrid (left = component helps)")
ax.scatter([], [], color=GREY, s=30, label=f"r4.2 (full hybrid {base['r4.2']:.3f})")
ax.scatter([], [], facecolor="white", edgecolor=GREY, s=30, label=f"r5.2 (full hybrid {base['r5.2']:.3f})")
ax.legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(f"{OUT}/fig06_ablations.png"); plt.close(fig)

# ---------- Fig 7 semantic signals ----------
lab7 = {"http_js_self_dense": "Web JS drift vs own history", "http_js_peer_dense": "Web JS drift vs peers",
        "http_ot_self_dense": "Web OT drift vs own history", "http_ot_peer_dense": "Web OT drift vs peers",
        "email_js_self_dense": "Email JS drift vs own history", "email_ot_self_dense": "Email OT drift vs own history",
        "file_ot_peer_dense": "File OT drift vs peers", "file_js_self_dense": "File JS drift vs own history"}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
for ax, (rel, p) in zip(axs, [("r4.2", R4), ("r5.2", R5)]):
    e = pd.read_csv(f"{p}/c6_semantic_signal_effects.csv").set_index("feature")
    ks = [k for k in lab7 if k in e.index]
    y = np.arange(len(ks))[::-1]
    ax.barh(y + 0.18, e.loc[ks, "auc_all_weeks"], height=0.34, color=GREY, label="all weeks")
    ax.barh(y - 0.18, e.loc[ks, "auc_given_activity"], height=0.34, color=ACC, label="weeks with activity in that source")
    ax.axvline(0.5, color="#444444", lw=0.7, ls="--")
    ax.set_xlim(0.3, 0.95); ax.set_yticks(y); ax.set_yticklabels([lab7[k] for k in ks], fontsize=7.5)
    ax.set_title(rel, fontsize=9)
h_, l_ = axs[0].get_legend_handles_labels()
fig.supxlabel("univariate AUC, malicious versus benign user-weeks", fontsize=8.5, y=0.07)
fig.legend(h_, l_, frameon=False, fontsize=7.5, loc="lower center", ncol=2, bbox_to_anchor=(0.55, -0.03))
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.savefig(f"{OUT}/fig07_semantic_signals.png"); plt.close(fig)

# ---------- Fig 8 gate ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, (rel, p) in zip(axs, [("r4.2", R4), ("r5.2", R5)]):
    q = pd.read_csv(f"{p}/proposed_test_predictions.csv.gz")
    ins = set(q.loc[q.y_det == 1, "user"])
    g = np.where(q.y_det == 1, "malicious weeks", np.where(q.user.isin(ins), "insiders, other weeks", "benign users"))
    data = [q.gate_behaviour[g == k].dropna().values for k in ["benign users", "insiders, other weeks", "malicious weeks"]]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True)
    for m_ in bp["medians"]:
        m_.set_color("#222222")
    for b, c in zip(bp["boxes"], [GREY, GREY, ACC]):
        b.set_facecolor(c); b.set_alpha(0.5)
    ax.set_yticks([1, 2, 3]); ax.set_yticklabels(["benign users", "insiders,\nother weeks", "malicious\nweeks"], fontsize=7.5)
    ax.set_xlabel("mean gate value (1 = behaviour, 0 = semantics)"); ax.set_title(rel, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig08_gate.png"); plt.close(fig)

# ---------- Fig 9 per scenario ----------
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for ax, m, lab in [(axs[0], "det_auprc", "Detection AUC-PR"), (axs[1], "user_detection_rate", "Insiders detected")]:
    for j, (rel, p, c) in enumerate([("r4.2", R4, GREY), ("r5.2", R5, ACC)]):
        t = pd.read_csv(f"{p}/TABLE_per_scenario.csv"); t = t[t.model == FINAL_H].set_index("scenario")
        xs = np.array([1, 2, 3, 4]); vals = [t[m].get(s, np.nan) for s in xs]
        ax.bar(xs + (j - 0.5) * 0.36, vals, width=0.36, color=c, label=rel)
        for x, v in zip(xs, vals):
            if not np.isnan(v): ax.text(x + (j - 0.5) * 0.36, v + 0.02, f"{v:.2f}", ha="center", fontsize=6.5)
    ax.set_xticks([1, 2, 3, 4]); ax.set_xticklabels(["S1", "S2", "S3", "S4"]); ax.set_ylim(0, 1.12); ax.set_title(lab, fontsize=9)
axs[0].legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig(f"{OUT}/fig09_scenarios.png"); plt.close(fig)

# ---------- Fig 10 lead time (from the final hybrid's own alerts) ----------
fig, ax = plt.subplots(figsize=(6.6, 3.0))
edges = np.arange(-63, 36, 7)
for j, (rel, p, c) in enumerate([("r4.2", R4, GREY), ("r5.2", R5, ACC)]):
    h = pd.read_csv(f"{p}/FINAL_hybrid_test_predictions.csv.gz")
    leads = []
    for (s_, f_, u), d_ in h.groupby(["seed", "fold", "user"]):
        if d_.y_det.sum() == 0:
            continue
        on, en = d_.loc[d_.y_det == 1, "week"].min(), d_.loc[d_.y_det == 1, "week"].max()
        al = d_[(d_.week >= on - 4) & (d_.week <= en) & (np.maximum(d_.p_det, d_.p_pred) > d_.thr)]
        if len(al): leads.append(7 * (on - al.week.min()))
    leads = np.array(leads)
    vals = np.arange(-63, 29, 7)
    share = np.array([(leads == v).mean() for v in vals])
    ax.bar(vals + (j - 0.5) * 3, share, width=3, color=c,
           label=f"{rel}: mean {leads.mean():.1f} days; {np.mean(leads >= 7) * 100:.0f}% of detected insiders ≥ 1 week early")
ax.axvline(0, color="#444444", lw=0.8, ls="--")
ax.set_xticks(np.arange(-63, 29, 7)); ax.tick_params(axis="x", labelsize=7)
ax.set_xlabel("Days from first alert to attack onset (positive = before onset; capped at 28 by the 4-week horizon)")
ax.set_ylabel("Share of detected insiders"); ax.legend(frameon=False, fontsize=7.2, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUT}/fig10_lead_time.png"); plt.close(fig)

# ---------- Fig 11 LOSO heatmap ----------
lo = pd.read_csv(f"{LO}/LOSO_results_per_fold.csv")
keep = {"SemDrift-HEW hybrid (FINAL MODEL)": "SemDrift-HEW (hybrid)", "Hybrid: FINAL without text + GBDT": "SemDrift-HEW without text",
        "Open-set hybrid: FINAL + Isolation Forest (pre-specified)": "Open-set hybrid (+ IF)",
        "Hybrid: PS-PEW-SemOT (full) + GBDT": "Full model (hybrid)", "Baseline: GBDT (raw + semantic drift)": "GBDT raw+SemDrift",
        "Baseline: GBDT (raw behaviour)": "GBDT raw", "Baseline: IsolationForest (behaviour)": "Isolation Forest"}
fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
for ax, m, lab in [(axs[0], "det_auprc", "Detection AUC-PR"), (axs[1], "user_detection_rate", "Insiders detected")]:
    M = lo[lo.method.isin(keep)].pivot_table(index="method", columns="held_out_scenario", values=m).loc[list(keep)]
    im = ax.imshow(M.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.values[i, j]; ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.6 else "#222222")
    ax.set_xticks(range(4)); ax.set_xticklabels([f"S{s}" for s in M.columns]); ax.set_xlabel("held-out (unseen) scenario")
    ax.set_yticks(range(len(keep))); ax.set_yticklabels(list(keep.values()) if ax is axs[0] else [], fontsize=7.5)
    ax.set_title(lab, fontsize=9)
fig.tight_layout(); fig.savefig(f"{OUT}/fig11_loso.png"); plt.close(fig)
print(sorted(os.listdir(OUT)))
