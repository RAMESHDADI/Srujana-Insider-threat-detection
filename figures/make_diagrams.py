import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "out")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "dejavusans"})
C = dict(inp="#DAE8FC", inpE="#6C8EBF", orange="#F0A30A", orangeE="#BD7000", yellow="#E3C800", yellowE="#B09500",
         red="#FA6800", redE="#C73500", purpleP="#E1D5E7", purpleE="#9673A6", tab="#76608A", greenP="#D5E8D4", greenE="#82B366",
         peachP="#FAD7AC", peachE="#B46504", pink="#E6D0DE", pinkE="#996185", rose="#F8CECC", roseE="#B85450",
         green2="#C5E0B4", grey="#F5F5F5", greyE="#666666", gold="#FFCD28", goldE="#D79B00")


GEOM = {}
CHECK = []
import re as _re
def _plain(l):
    t = _re.sub(r"\\[a-zA-Z]+", "x", l); t = _re.sub(r"[${}^_]", "", t)
    return t


def box(ax, x, y, w, h, lines, fc, ec, fs=6.3, bold_first=True, r=0.012, lw=1.0, ls="-", z=3, color="#111111"):
    ky = GEOM["ky"]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    fig = ax.figure; rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    padx, pady = 0.012, 0.007
    while True:
        n = len(lines); lh = fs * 1.30 / 72 * ky
        y0 = y + h / 2 + (n - 1) * lh / 2
        ts = [ax.text(x + w / 2, y0 - i * lh, l, ha="center", va="center", fontsize=fs, zorder=z + 1, color=color,
                      fontweight="bold" if (i == 0 and bold_first) else "normal") for i, l in enumerate(lines)]
        ok = True
        for t in ts:
            bb = t.get_window_extent(rend); (x0, y0_), (x1, y1_) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            if x0 < x + padx * 0.5 or x1 > x + w - padx * 0.5 or y0_ < y + pady * 0.4 or y1_ > y + h - pady * 0.4:
                ok = False
        if ok or fs <= 4.6:
            if not ok: CHECK.append(("still", lines[0]))
            return
        for t in ts: t.remove()
        fs -= 0.15


def panel(ax, x, y, w, h, title, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.018", fc=fc, ec=ec, lw=1.2, zorder=1))
    tw = 0.012 * len(title) + 0.04
    ax.add_patch(FancyBboxPatch((x + w / 2 - tw / 2, y + h - 0.018), tw, 0.026, boxstyle="square,pad=0", fc=C["tab"], ec=C["tab"], zorder=2))
    ax.text(x + w / 2, y + h - 0.005, title, ha="center", va="center", fontsize=7.8, color="white", fontweight="bold", zorder=3)


def arr(ax, pts, ls="-", c="#111111", lw=1.0):
    for (x0, y0), (x1, y1) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x0, x1], [y0, y1], color=c, lw=lw, ls=ls, zorder=2)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=lw, ls=ls, mutation_scale=9), zorder=2)


# =============================== Figure 1 ===============================
fig, ax = plt.subplots(figsize=(7.4, 9.73)); ax.set_xlim(0, 1); ax.set_ylim(0.09, 1.4); ax.axis("off"); GEOM.update(ky=1.31 / 9.73, kx=1 / 7.4)
Y = lambda v: v * 1.4

# inputs
box(ax, 0.02, 1.325, 0.30, 0.058, ["CERT activity logs", "logon · device · file · email · web"], C["inp"], C["inpE"])
box(ax, 0.35, 1.325, 0.30, 0.058, ["Documents per user-day", "≤ 30 emails, ≤ 30 files, ≤ 15 new web pages"], C["inp"], C["inpE"])
box(ax, 0.68, 1.325, 0.30, 0.058, ["Organisational context", "same-week peers; OCEAN-GMM groups"], C["inp"], C["inpE"])

# encoders row
box(ax, 0.02, 1.215, 0.30, 0.075, ["Behaviour encoder", "28 / 32 daily counts → weekly sums", r"$r=\log(1+c)$; logon hours / 24", "8-week window, left-padded"], C["orange"], C["orangeE"])
box(ax, 0.35, 1.215, 0.30, 0.075, ["Sentence encoder (frozen)", "all-MiniLM-L6-v2, 128 tokens", "mean pooling + L2, 384-D", "PCA-64 fitted on first 90 days"], C["yellow"], C["yellowE"])
box(ax, 0.68, 1.215, 0.30, 0.075, ["Reference clouds", r"$R^{self}$: ≤ 64 docs, last 4 weeks", r"$R^{peer}$: ≤ 64 docs, same week", "k-NN bank: ≤ 256 earlier docs"], C["red"], C["redE"], color="white")
for xc in (0.17, 0.5, 0.83):
    arr(ax, [(xc, 1.325), (xc, 1.290)])

# Normalisation panel (left)
panel(ax, 0.02, 0.995, 0.30, 0.19, "NORM", C["purpleP"], C["purpleE"])
box(ax, 0.035, 1.105, 0.27, 0.052, ["Peer deviation  Eq. (3)", "same-week median/MAD, clip ±10"], C["yellow"], C["yellowE"], fs=6.8)
box(ax, 0.035, 1.045, 0.27, 0.052, ["Self deviation  Eq. (4)", "mean / std of previous 4 weeks"], C["yellow"], C["yellowE"], fs=6.8)
box(ax, 0.035, 1.005, 0.27, 0.032, [r"$x^b=[\,r\,;\,z^{peer}\,;\,z^{self}\,]$"], C["rose"], C["roseE"], fs=7, bold_first=False)
arr(ax, [(0.17, 1.215), (0.17, 1.172)])

# SemDrift panel
panel(ax, 0.35, 0.995, 0.63, 0.19, "SemDrift", C["purpleP"], C["purpleE"])
box(ax, 0.365, 1.098, 0.19, 0.062, ["Debiased Sinkhorn", r"$\varepsilon$=0.05, 60 iter.", r"$OT^{self}, OT^{peer}$  Eq. (9)"], C["yellow"], C["yellowE"], fs=6.6)
box(ax, 0.570, 1.098, 0.19, 0.062, ["Topic drift", "K = 32 prototypes, soft", r"$JS^{self}, JS^{peer}$  Eq. (11)"], C["yellow"], C["yellowE"], fs=6.6)
box(ax, 0.775, 1.098, 0.19, 0.062, ["Novelty + profile", "k-NN novelty  Eq. (12)", "entropy, count, flag"], C["yellow"], C["yellowE"], fs=6.6)
box(ax, 0.365, 1.045, 0.60, 0.045, ["Cloud $C_{u,t}$: ≤ 32 projected docs per source (email, file, web) per user-week",
                                    "3 sources × 8 statistics = 24-D, label-free z-score, clip ±10"], C["pink"], C["pinkE"], fs=6.6, bold_first=False)
box(ax, 0.365, 1.005, 0.60, 0.032, [r"$x^s \in \mathbb{R}^{24}$  (semantic drift vector of week t)"], C["rose"], C["roseE"], fs=7, bold_first=False)
arr(ax, [(0.5, 1.215), (0.5, 1.172)]); arr(ax, [(0.83, 1.215), (0.83, 1.172)])

# Dual-stream transformer panel
panel(ax, 0.02, 0.585, 0.70, 0.39, "DUAL-STREAM TRANSFORMER", C["greenP"], C["greenE"])
box(ax, 0.04, 0.888, 0.31, 0.06, ["Input projection (behaviour)", "Linear + LayerNorm → d = 64", "+ learned positional embedding"], C["green2"], C["greenE"], fs=6.6)
box(ax, 0.39, 0.888, 0.31, 0.06, ["Input projection (semantics)", "Linear + LayerNorm → d = 64", "+ learned positional embedding"], C["green2"], C["greenE"], fs=6.6)
box(ax, 0.04, 0.795, 0.31, 0.076, ["Transformer encoder  Eq. (13)", "2 pre-norm layers, 4 heads", "FFN 128, dropout 0.2", "key-padding mask"], C["orange"], C["orangeE"], fs=6.6)
box(ax, 0.39, 0.795, 0.31, 0.076, ["Transformer encoder  Eq. (13)", "2 pre-norm layers, 4 heads", "FFN 128, dropout 0.2", "key-padding mask"], C["yellow"], C["yellowE"], fs=6.6)
box(ax, 0.04, 0.718, 0.31, 0.058, ["Behaviour → Semantics", "MHA, 4 heads + residual", "Eq. (14)"], C["gold"], C["goldE"], fs=6.6)
box(ax, 0.39, 0.718, 0.31, 0.058, ["Semantics → Behaviour", "MHA, 4 heads + residual", "Eq. (14)"], C["gold"], C["goldE"], fs=6.6)
box(ax, 0.04, 0.652, 0.66, 0.053, ["Element-wise gate  Eq. (15)", r"$G=\sigma([\tilde{H}_b \Vert \tilde{H}_s]W_g+b_g)$,   $H=\mathrm{LN}(G\odot\tilde{H}_b+(1-G)\odot\tilde{H}_s)$"],
    C["rose"], C["roseE"], fs=6.7)
box(ax, 0.04, 0.598, 0.20, 0.042, ["Masked attention", "pooling  Eq. (16)"], C["green2"], C["greenE"], fs=6.6)
box(ax, 0.27, 0.598, 0.20, 0.042, ["Detection head", "MLP → $\\ell^{det}$"], C["inp"], C["inpE"], fs=6.6)
box(ax, 0.50, 0.598, 0.20, 0.042, ["Prediction head", "MLP → $\\ell^{pred}$ (≤ 4 wks)"], C["inp"], C["inpE"], fs=6.6)
for xc in (0.195, 0.545):
    arr(ax, [(xc, 0.888), (xc, 0.871)]); arr(ax, [(xc, 0.795), (xc, 0.776)]); arr(ax, [(xc, 0.718), (xc, 0.705)])
arr(ax, [(0.30, 0.795), (0.44, 0.776)], c="#555555", lw=0.8); arr(ax, [(0.44, 0.795), (0.30, 0.776)], c="#555555", lw=0.8)
ax.text(0.37, 0.789, "K, V", fontsize=5.6, ha="center", va="bottom", color="#555555", zorder=6)
arr(ax, [(0.14, 0.655), (0.14, 0.640)]); arr(ax, [(0.24, 0.619), (0.27, 0.619)])
ax.plot([0.14, 0.14, 0.60], [0.598, 0.591, 0.591], color="#111111", lw=1, zorder=2); arr(ax, [(0.60, 0.591), (0.60, 0.598)])
# feed lines
arr(ax, [(0.17, 0.995), (0.17, 0.948)]); arr(ax, [(0.62, 0.995), (0.62, 0.948)])

# GBDT branch
panel(ax, 0.745, 0.585, 0.235, 0.385, "GBDT", C["peachP"], C["peachE"])
box(ax, 0.76, 0.865, 0.205, 0.07, ["Window summary", "last week, mean, max", "of each input feature"], C["orange"], C["orangeE"], fs=6.6)
box(ax, 0.76, 0.755, 0.205, 0.09, ["3 candidate sets", "(a) raw behaviour", "(b) raw + peer + SemDrift", "(c) all features"], C["yellow"], C["yellowE"], fs=6.6)
box(ax, 0.76, 0.655, 0.205, 0.08, ["HistGradientBoosting", "300 iter., lr 0.05", "balanced class weights"], C["red"], C["redE"], fs=6.6, color="white")
box(ax, 0.76, 0.598, 0.205, 0.042, ["Select best on", "validation users only"], C["rose"], C["roseE"], fs=6.6)
arr(ax, [(0.8625, 0.865), (0.8625, 0.845)]); arr(ax, [(0.8625, 0.755), (0.8625, 0.735)]); arr(ax, [(0.8625, 0.655), (0.8625, 0.640)])
arr(ax, [(0.98, 1.02), (0.992, 1.02), (0.992, 0.90), (0.965, 0.90)], ls="--", c="#555555", lw=0.8)
ax.text(0.996, 0.96, "xᵇ, xˢ", fontsize=6.3, rotation=90, va="center", color="#555555")

# training box
box(ax, 0.02, 0.475, 0.45, 0.085, ["Training objective  Eq. (17)", "focal loss (γ = 2, α = 0.75) on detection + masked prediction",
                                   "AdamW 1e-3, wd 1e-4, batch 256, clip 1.0, noise σ = 0.05",
                                   "30k windows / epoch (15% positive), early stop 6, ≤ 40 epochs"], C["grey"], C["greyE"], fs=6.4)
arr(ax, [(0.37, 0.598), (0.37, 0.560)], ls="--", c="#555555", lw=0.8)

# fusion panel
panel(ax, 0.49, 0.295, 0.49, 0.265, "FUSION + ALERT", C["peachP"], C["peachE"])
box(ax, 0.51, 0.455, 0.215, 0.07, ["Rank calibration", r"$\rho_V(s)$ on the validation", "scores of each model"], C["gold"], C["goldE"], fs=6.6)
box(ax, 0.745, 0.455, 0.215, 0.07, ["Rank fusion  Eq. (18)", r"$s^H=\frac{1}{2}(\rho_{V^T}(s^T)+\rho_{V^G}(s^G))$", "for det and pred"], C["pink"], C["pinkE"], fs=6.6)
box(ax, 0.51, 0.355, 0.45, 0.075, ["Alert rule  Eq. (19)", "alert if max(fused detection, fused prediction) > θ",
                                   r"$\theta=Q_{0.99}$ of benign validation users (1% FPR)"], C["rose"], C["roseE"], fs=6.7)
box(ax, 0.51, 0.305, 0.45, 0.035, ["lead time = 7 (τᵤ − t*) days for the first alert from H weeks before onset"], C["grey"], C["greyE"], fs=6.3, bold_first=False)
arr(ax, [(0.725, 0.49), (0.745, 0.49)]); arr(ax, [(0.735, 0.455), (0.735, 0.430)])
arr(ax, [(0.53, 0.585), (0.53, 0.525)]); ax.text(0.537, 0.548, r"$s^T$", fontsize=6.5, va="center", zorder=6)
arr(ax, [(0.8625, 0.598), (0.8625, 0.525)]); ax.text(0.869, 0.548, r"$s^G$", fontsize=6.5, va="center", zorder=6)

# outputs
box(ax, 0.06, 0.315, 0.38, 0.12, ["Explanation for the analyst", "mean gate value G (behaviour vs content)", "top SemDrift statistics of the week",
                                  "alerting week and lead time"], C["green2"], C["greenE"], fs=6.6)
arr(ax, [(0.51, 0.39), (0.44, 0.39)], ls="--", c="#555555", lw=0.8)
ax.add_patch(plt.Circle((0.735, 0.19), 0.075, fc="#B9E0A5", ec=C["greenE"], lw=1.2, zorder=3))
ax.text(0.735, 0.20, "ALERT /", ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
ax.text(0.735, 0.175, "NO ALERT", ha="center", va="center", fontsize=8, fontweight="bold", zorder=4)
arr(ax, [(0.735, 0.305), (0.735, 0.268)])
fig.savefig(os.path.join(OUT, "fig01_architecture.png")); plt.close(fig)

# =============================== Figure 2 ===============================
fig, ax = plt.subplots(figsize=(7.4, 7.6)); ax.set_xlim(0, 1); ax.set_ylim(0, 1.03); ax.axis("off"); GEOM.update(ky=1.03 / 7.6, kx=1 / 7.4)
# data row
box(ax, 0.02, 0.925, 0.30, 0.075, ["CERT Insider Threat Test Dataset", "KiltHub DOI 10.1184/R1/12841247", "SHA-256 verified archives"], C["inp"], C["inpE"])
box(ax, 0.35, 0.925, 0.30, 0.075, ["Ground truth", "official answer key only", "malicious week = ≥ 1 listed event"], C["inp"], C["inpE"])
box(ax, 0.68, 0.925, 0.30, 0.075, ["Pre-processing", "chunked log readers; web log", "streamed and slimmed losslessly"], C["inp"], C["inpE"])
arr(ax, [(0.32, 0.9625), (0.35, 0.9625)]); arr(ax, [(0.65, 0.9625), (0.68, 0.9625)])

panel(ax, 0.02, 0.715, 0.96, 0.175, "LEAKAGE GUARDS", C["purpleP"], C["purpleE"])
g = [["User-level splits", "no user in both", "train and test"], ["Label-free encoders", "PCA, prototypes fitted", "on first 90 days only"],
     ["Validation users", "early stopping, GBDT", "choice, threshold θ"], ["Causal features", "self history uses only", "previous 4 weeks"],
     ["Frozen design", "no change after", "r4.2 development"]]
for i, l in enumerate(g):
    box(ax, 0.035 + i * 0.19, 0.735, 0.175, 0.115, l, C["yellow"], C["yellowE"], fs=5.7)
arr(ax, [(0.5, 0.925), (0.5, 0.890)])

panel(ax, 0.02, 0.355, 0.96, 0.33, "EVALUATION STAGES", C["greenP"], C["greenE"])
st = [("1  Development", ["CERT r4.2", "1,000 users, 70 insiders", "scenarios 1–3", "5 seeds × 5 user folds", "= 25 paired runs", "design + 12 ablations"], C["orange"], C["orangeE"], "#111111"),
      ("2  Confirmation", ["CERT r5.2", "2,000 users, 99 insiders", "scenarios 1–4", "frozen model, unchanged", "5 seeds × 5 folds", "= 25 paired runs"], C["yellow"], C["yellowE"], "#111111"),
      ("3  Unseen attacks", ["leave-one-scenario-out", "on r5.2", "held-out insiders only", "in test; validation from", "other scenarios", "4 × 15 = 60 runs"], C["red"], C["redE"], "white"),
      ("4  Stress test", ["CERT r6.2", "4,000 users", "1 insider per scenario", "every test insider", "unseen in training", "3 seeds × 5 folds"], C["pinkE"], C["pinkE"], "white")]
for i, (t, l, fc, ec, col) in enumerate(st):
    box(ax, 0.035 + i * 0.237, 0.39, 0.215, 0.24, [t] + l, fc, ec, fs=6.3, color=col)
    if i < 3:
        arr(ax, [(0.035 + i * 0.237 + 0.215, 0.51), (0.035 + (i + 1) * 0.237, 0.51)])
arr(ax, [(0.5, 0.715), (0.5, 0.685)])

panel(ax, 0.02, 0.03, 0.47, 0.295, "METRICS", C["peachP"], C["peachE"])
box(ax, 0.035, 0.195, 0.44, 0.095, ["Window level", "detection AUC-ROC, AUC-PR (primary)", "recall of malicious weeks at 1% FPR", "prediction AUC-ROC / AUC-PR before onset"], C["gold"], C["goldE"], fs=6.6)
box(ax, 0.035, 0.05, 0.44, 0.125, ["User level", "share of insiders detected", "benign users with ≥ 1 false alarm", "mean lead time (days)", "share flagged ≥ 1 week early"], C["gold"], C["goldE"], fs=6.6)
panel(ax, 0.51, 0.03, 0.47, 0.295, "STATISTICS", C["peachP"], C["peachE"])
box(ax, 0.525, 0.195, 0.44, 0.095, ["Paired comparison", "two-sided Wilcoxon signed-rank test", "over identical seeds and folds", "runs won reported beside every p"], C["rose"], C["roseE"], fs=6.6)
box(ax, 0.525, 0.05, 0.44, 0.125, ["Uncertainty", "mean ± standard deviation over runs", "95% bootstrap confidence intervals", "univariate AUC of SemDrift statistics", "personality tests (Mann-Whitney, R²)"], C["rose"], C["roseE"], fs=6.6)
arr(ax, [(0.255, 0.355), (0.255, 0.325)]); arr(ax, [(0.745, 0.355), (0.745, 0.325)])
fig.savefig(os.path.join(OUT, "fig02_protocol.png")); plt.close(fig)
print("overflow:", CHECK)
