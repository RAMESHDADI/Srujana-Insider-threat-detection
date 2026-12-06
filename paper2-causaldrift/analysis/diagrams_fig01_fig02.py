
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import os
os.makedirs("p2/fig", exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
C = dict(inp=("#DAE8FC","#6C8EBF"), kin=("#FAD7AC","#B46504"), net=("#E1D5E7","#9673A6"), fus=("#D5E8D4","#82B366"),
         att=("#F8CECC","#B85450"), out=("#FFF2CC","#D6B656"), grey=("#F5F5F5","#666666"))
FAIL=[]
def box(ax, x, y, w, h, lines, col, fs=7.0):
    fc, ec = col
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=ec, lw=1.0, zorder=3))
    rend = ax.figure.canvas.get_renderer(); inv = ax.transData.inverted()
    while True:
        n = len(lines); lh = fs*1.32/72 / ax.figure.get_figheight() * (ax.get_ylim()[1]-ax.get_ylim()[0]) / ax.get_position().height
        y0 = y + h/2 + (n-1)*lh/2
        ts = [ax.text(x+w/2, y0-i*lh, l, ha="center", va="center", fontsize=fs, zorder=4,
                      fontweight="bold" if i == 0 else "normal") for i, l in enumerate(lines)]
        ok = True
        for t in ts:
            bb = t.get_window_extent(rend); (a0,b0),(a1,b1) = inv.transform([(bb.x0,bb.y0),(bb.x1,bb.y1)])
            if a0 < x+0.006 or a1 > x+w-0.006 or b0 < y+0.003 or b1 > y+h-0.003: ok = False
        if ok or fs <= 5.6:
            if not ok: FAIL.append(lines[0])
            return
        for t in ts: t.remove()
        fs -= 0.2
def panel(ax, x, y, w, h, title, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.015", fc=col[0], ec=col[1], lw=1.2, zorder=1, alpha=0.35))
    ax.text(x+0.012, y+h-0.012, title, ha="left", va="top", fontsize=8.6, fontweight="bold", zorder=2)
def arr(ax, p0, p1, c="#222222", ls="-"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0, ls=ls, mutation_scale=9), zorder=2)

# ===================== Figure 1: architecture =====================
fig, ax = plt.subplots(figsize=(7.2, 8.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1.17); ax.axis("off")
fig.subplots_adjust(0, 0, 1, 1)
# input
box(ax, 0.03, 1.085, 0.94, 0.06, ["CERT activity logs, one row per user-day",
     "logon · device · file · email · web (http) counts and hour statistics; LDAP role and department"], C["inp"])
# C1
panel(ax, 0.015, 0.79, 0.97, 0.275, "(a) C1  Drift kinematics: causal, label-free (Eqs. 1–8)", C["kin"])
W=0.215; xs=[0.03, 0.27, 0.51, 0.75]
box(ax, xs[0], 0.83, W, 0.19, ["Adaptive self-baseline", "EWMA mean and variance", "half-life 30 days", "7-day guard: recent days", "not absorbed", "Eqs. (1)–(2)"], C["kin"])
box(ax, xs[1], 0.83, W, 0.19, ["Drift gating and resets", "day not absorbed when", "mean |z| > 2.5", "role change: half-life 3", "for 14 days", "Eq. (3)"], C["kin"])
box(ax, xs[2], 0.83, W, 0.19, ["Peer correction", "z̃ = z − median z of the", "same department and day", "removes organisation-wide", "events", "Eq. (4)"], C["kin"])
box(ax, xs[3], 0.83, W, 0.19, ["Multi-scale kinematics", "state S7, S28 (EWMA)", "velocity V7, V28", "acceleration A7", "modality drift D_m = max|z̃|", "Eqs. (5)–(8)"], C["kin"])
for i in range(3): arr(ax, (xs[i]+W, 0.925), (xs[i+1], 0.925))
arr(ax, (0.5, 1.085), (0.5, 1.065))
# C2
panel(ax, 0.015, 0.41, 0.97, 0.355, "(b) C2  CausalDrift-Net and hybrid scoring (Eqs. 9–16)", C["net"])
arr(ax, (0.5, 0.79), (0.5, 0.765))
W2=0.17; xs2=[0.03, 0.22, 0.41, 0.60, 0.79]
box(ax, xs2[0], 0.585, W2, 0.14, ["Input window", "56 days × channels", "grouped by modality", "linear projection", "+ modality embedding", "Eq. (9)"], C["net"])
box(ax, xs2[1], 0.585, W2, 0.14, ["Shared causal TCN", "dilations 1,2,4,8,16", "kernel 3, width 32", "receptive field 63 d", "no look-ahead", "Eq. (10)"], C["net"])
box(ax, xs2[2], 0.585, W2, 0.14, ["Cross-modal attention", "tokens = 5 modalities", "+ context, per day", "4 heads, residual", "+ LayerNorm", "Eq. (11)"], C["net"])
box(ax, xs2[3], 0.585, W2, 0.14, ["Modality attention", "weights β_m per day", "temporal attention", "pooling + last day", "", "Eqs. (12)–(13)"], C["net"])
box(ax, xs2[4], 0.585, W2, 0.14, ["Two heads", "detection (day t)", "prediction (onset", "within 28 days)", "focal loss", "Eq. (14)"], C["net"])
for i in range(4): arr(ax, (xs2[i]+W2, 0.655), (xs2[i+1], 0.655))
box(ax, 0.03, 0.44, 0.30, 0.115, ["GBDT partner", "kinematic or raw features,", "chosen on validation users only"], C["fus"])
box(ax, 0.36, 0.44, 0.30, 0.115, ["CausalDrift-H (final)", "rank fusion of network and GBDT", "max of daily scores per week; Eq. (15)"], C["fus"])
box(ax, 0.69, 0.44, 0.28, 0.115, ["Alerting", "threshold at 1% false-positive", "rate on benign validation users", "Eq. (16)"], C["out"])
arr(ax, (0.875, 0.585), (0.6, 0.555)); arr(ax, (0.33, 0.4975), (0.36, 0.4975)); arr(ax, (0.66, 0.4975), (0.69, 0.4975))
# C3
panel(ax, 0.015, 0.02, 0.97, 0.365, "(c) C3  Cross-modal attribution and explanation (Eqs. 17–21)", C["att"])
arr(ax, (0.83, 0.44), (0.83, 0.385))
W3=0.215
box(ax, 0.03, 0.2, W3, 0.15, ["Normalised drift", "D_m,t / q99_m from", "benign training users", "first exceedance day", "per modality", "Eq. (17)"], C["att"])
box(ax, 0.27, 0.2, W3, 0.15, ["Pairwise Granger tests", "lag 2, F-test, α = 0.05", "on the drift series of", "the analysed window", "", "Eq. (18)"], C["att"])
box(ax, 0.51, 0.2, W3, 0.15, ["CMAN rule", "edge i→j if earlier and", "Granger-significant;", "trigger = earliest source", "of an edge", "Eqs. (19)–(20)"], C["att"])
box(ax, 0.75, 0.2, W3, 0.15, ["Analyst output", "trigger modality,", "drift order, causal links,", "nearest drift signature,", "narrative", "Eq. (21)"], C["out"])
for x in (0.245, 0.485, 0.725): arr(ax, (x, 0.275), (x+0.025, 0.275))
box(ax, 0.03, 0.045, 0.455, 0.12, ["Two analysis windows", "retrospective: 28 days before onset to end of attack", "at-alert: 56 days ending at the first alert"], C["grey"])
box(ax, 0.51, 0.045, 0.455, 0.12, ["Evaluation against the CERT answer key", "trigger accuracy, Kendall τ of order, edge F1,", "Jaccard of involved modalities; coupling test"], C["grey"])
fig.savefig("p2/fig/fig01_architecture.png", dpi=400, bbox_inches="tight")
plt.close(fig)

# ===================== Figure 2: protocol =====================
fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 0.48); ax.axis("off"); fig.subplots_adjust(0,0,1,1)
box(ax, 0.02, 0.27, 0.30, 0.18, ["Development: CERT r4.2", "1,000 users, 70 insiders,", "scenarios 1–3", "5 seeds × 5 user folds = 25 runs", "all ablations"], C["inp"])
box(ax, 0.35, 0.27, 0.30, 0.18, ["Confirmation: CERT r5.2", "2,000 users, 99 insiders,", "scenarios 1–4", "configuration frozen on r4.2", "25 paired runs"], C["inp"])
box(ax, 0.68, 0.27, 0.30, 0.18, ["Unseen attacks: LOSO on r5.2", "each scenario held out in turn", "its insiders only in test", "3 seeds × 5 folds = 15 runs", "per scenario, 60 in total"], C["inp"])
arr(ax, (0.32, 0.36), (0.35, 0.36)); arr(ax, (0.65, 0.36), (0.68, 0.36))
box(ax, 0.02, 0.03, 0.47, 0.2, ["Leakage guards (every stage)", "splits by user, never by record", "validation users only: early stopping, model choice,", "GBDT partner and the 1% false-positive threshold", "baselines and kinematics strictly causal"], C["grey"])
box(ax, 0.51, 0.03, 0.47, 0.2, ["Paired comparison", "identical weekly windows, labels and metrics", "as the semantic-drift model of the companion study", "two-sided Wilcoxon signed-rank tests over runs", "attribution scored against the answer key"], C["grey"])
fig.savefig("p2/fig/fig02_protocol.png", dpi=400, bbox_inches="tight")
plt.close(fig)
print("shrunk-fail:", FAIL)
