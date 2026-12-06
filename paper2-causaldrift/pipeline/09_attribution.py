_ev = data["events"]
_ev = _ev[_ev["modality"].isin(MODS) & _ev["user"].isin(list(onset_d))]
TRUE_FIRST = _ev.groupby(["user", "modality"])["ts"].min().reset_index().sort_values(["user", "ts"])
TRUE_FIRST["d"] = TRUE_FIRST["ts"].dt.normalize()
# drift series are daily, so modalities whose first malicious event falls on the same day are tied
TRUE_RANK = {u: dict(zip(g["modality"], g["d"].rank(method="dense").astype(int) - 1)) for u, g in TRUE_FIRST.groupby("user")}
TRUE_ORDER = {u: list(g["modality"]) for u, g in TRUE_FIRST.groupby("user")}
TRUE_TXT = {u: " > ".join("+".join(sorted(m for m, k in r.items() if k == lv)) for lv in sorted(set(r.values())))
            for u, r in TRUE_RANK.items()}


def granger_p(x, y, p=GRANGER_LAG):
    """p-value of 'x Granger-causes y' (lag p, OLS F-test)."""
    n = len(y) - p
    if n < 3 * p + 4 or np.std(x) < 1e-6 or np.std(y) < 1e-6:
        return 1.0
    Y = y[p:]
    lag = lambda s: np.stack([s[p - k - 1: len(s) - k - 1] for k in range(p)], 1)
    Xr = np.c_[np.ones(n), lag(y)]
    Xf = np.c_[Xr, lag(x)]
    rss = lambda A: np.sum((Y - A @ np.linalg.lstsq(A, Y, rcond=None)[0]) ** 2)
    rr, rf = rss(Xr), rss(Xf)
    df2 = n - Xf.shape[1]
    if rf <= 1e-12 or df2 <= 0:
        return 1.0
    Fv = ((rr - rf) / p) / (rf / df2)
    return float(stats.f.sf(Fv, p, df2))


def gc_matrix(Dw):
    M = Dw.shape[1]
    P = np.ones((M, M))
    for i in range(M):
        for j in range(M):
            if i != j:
                P[i, j] = granger_p(Dw[:, i], Dw[:, j])
    return P


def explain(Dw, thr_m, beta_w=None, alert_pos=None):
    """Explanations of one window. Returns dict method -> (trigger, order, edges, involved)."""
    M = Dw.shape[1]
    exceed = Dw > thr_m[None, :]
    first = np.array([np.argmax(exceed[:, m]) if exceed[:, m].any() else 10 ** 6 for m in range(M)])
    strength = (Dw / thr_m[None, :]).max(0)
    inv = [m for m in range(M) if first[m] < 10 ** 6]
    tp_order = sorted(inv, key=lambda m: (first[m], -strength[m]))
    P = gc_matrix(Dw)
    sig = (P < GRANGER_ALPHA)
    out = {}
    out["TP"] = (tp_order[0] if tp_order else None, tp_order, set(zip(tp_order[:-1], tp_order[1:])), set(inv))
    lw = -np.log10(np.clip(P, 1e-12, 1))
    net = lw.sum(1) - lw.sum(0)
    gc_order = list(np.argsort(-net))
    gc_inv = set(np.flatnonzero(sig.any(0) | sig.any(1)))
    out["GC"] = (gc_order[0], [m for m in gc_order if m in gc_inv] or gc_order[:1],
                 {(i, j) for i in range(M) for j in range(M) if sig[i, j]}, gc_inv)
    edges = {(i, j) for i in inv for j in inv if i != j and sig[i, j] and first[i] <= first[j]}
    srcs = [m for m in tp_order if any(e[0] == m for e in edges)]
    trig = srcs[0] if srcs else (tp_order[0] if tp_order else None)
    out["CMAN"] = (trig, tp_order, edges if edges else set(zip(tp_order[:-1], tp_order[1:])), set(inv))
    if beta_w is not None:
        mb = beta_w.mean(0)
        t0 = alert_pos if alert_pos is not None else len(beta_w) - 1
        b_order = list(np.argsort(-mb))
        out["Attention"] = (int(np.argmax(beta_w[t0])), b_order, set(zip(b_order[:-1], b_order[1:])),
                            set(np.flatnonzero(mb > 1.0 / M)))
    return out, P, first


def score_expl(u, pred):
    """Compare one explanation with the answer key of insider u (day resolution, same-day modalities tied)."""
    rank = {MODS.index(m): k for m, k in TRUE_RANK.get(u, {}).items() if m in MODS}
    if not rank:
        return None
    trig, order, edges, inv = pred
    r = {"trigger_acc": float(trig is not None and rank.get(trig, -1) == 0)}
    common = [m for m in rank if m in order]
    if len(common) >= 2 and len({rank[m] for m in common}) >= 2:
        r["kendall_tau"] = stats.kendalltau([rank[m] for m in common], [order.index(m) for m in common])[0]
    te_ = {(i, j) for i in rank for j in rank if rank[j] == rank[i] + 1}
    if te_:
        ev_edges = {(i, j) for i, j in edges if not (i in rank and j in rank and rank[i] == rank[j])}
        tp = len(ev_edges & te_)
        pr = tp / len(ev_edges) if ev_edges else 0.0
        rc = tp / len(te_)
        r["edge_f1"] = 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0
    r["involved_jaccard"] = len(inv & set(rank)) / max(len(inv | set(rank)), 1)
    return r


ZC_ALL = KIN["full"][:, len(FEATS): 2 * len(FEATS)]          # department-corrected daily deviations
MOD_COLS = [np.array([i for i, f in enumerate(FEATS) if MOD_OF[f] == m]) for m in MODS]


def drift_thresholds(tr_rows):
    """v1.1: per-FEATURE benign 99th percentile of |z~| (training users only), so that a subtle
    feature (e.g. a few job-site visits) is judged against its own normal range, not the noisiest feature."""
    ben = tr_rows[~is_ins_d[tr_rows]]
    return np.maximum(np.quantile(np.abs(ZC_ALL[ben]), 0.99, axis=0), 0.5)


def mod_thresholds(tr_rows):
    """v1 (PRIMARY): per-MODALITY benign 99th percentile of D_m = max_f |z~_f| on training users."""
    ben = tr_rows[~is_ins_d[tr_rows]]
    return np.maximum(np.quantile(DRIFT_D[ben], 0.99, axis=0), 1e-3)


def drift_mod(rows, q):
    """Modality-level normalised drift D_{m,t} / q99_m (>1 = abnormal). Primary attribution signal."""
    return DRIFT_D[rows] / q[None, :]


def drift_attr(rows, Q):
    """Feature-normalised modality drift for attribution: A_{m,t} = max_{f in m} |z~_{t,f}| / q99_f  (>1 = abnormal)."""
    E = np.abs(ZC_ALL[rows]) / Q[None, :]
    return np.stack([E[:, c].max(1) for c in MOD_COLS], 1)


def prior_explainer(train_insiders):
    """Majority prior from training insiders: most frequent first-day modality, mean rank order."""
    ranks = [{MODS.index(m): k for m, k in TRUE_RANK[u].items() if m in MODS} for u in train_insiders if u in TRUE_RANK]
    ranks = [r for r in ranks if r]
    if not ranks:
        return None
    trig = pd.Series([m for r in ranks for m, k in r.items() if k == 0]).mode()[0]
    pos = pd.DataFrame(ranks).mean()
    order = list(pos.sort_values().index.astype(int))
    inv = set(pd.Series([m for r in ranks for m in r]).value_counts().loc[lambda s: s >= len(ranks) / 2].index.astype(int))
    return (int(trig), order, set(zip(order[:-1], order[1:])), inv)


def coupling_analysis(rows_te, dfn, seed, max_benign=3000):
    """Coordinated (malicious) vs coincidental (benign) multi-modal drift bursts."""
    users, dayn, wkk = U_d[rows_te], dd["dayn"].values[rows_te], dd["week"].values[rows_te]
    cand = []
    df = pd.DataFrame({"r": rows_te, "u": users, "w": wkk})
    last = df.groupby(["u", "w"])["r"].max().values
    for r in last:
        a = max(row_start[r], r - 6)
        drifting = np.flatnonzero((dfn(np.arange(a, r + 1)) > 1.0).any(0))
        if len(drifting) >= 2 and r - row_start[r] >= 27:
            mal = y_det_d[a:r + 1].max()
            cand.append((r, drifting, mal))
    if not cand:
        return []
    mal_c = [c for c in cand if c[2] > 0]
    ben_c = [c for c in cand if c[2] == 0]
    rng = np.random.default_rng(seed)
    if len(ben_c) > max_benign:
        ben_c = [ben_c[i] for i in rng.choice(len(ben_c), max_benign, replace=False)]
    out = []
    for r, drifting, mal in mal_c + ben_c:
        Dw = dfn(np.arange(r - 27, r + 1))
        lw = [-np.log10(max(granger_p(Dw[:, i], Dw[:, j]), 1e-12)) for i in drifting for j in drifting if i != j]
        out.append(dict(mal=int(mal > 0), n_drifting=len(drifting), coupling=max(lw),
                        drift_sum=float(Dw[-7:, drifting].max(0).sum())))
    return out


def narrative(u, pred, P, first, win_rows, thr_m, sig_txt="", lead=None):
    trig, order, edges, inv = pred
    if trig is None:
        return f"User {u}: no modality exceeded its normal range in the analysed window."
    day0 = data["day0"]
    when = lambda m: (day0 + pd.Timedelta(days=int(dd["dayn"].values[win_rows[0]] + first[m]))).strftime("%d %b %Y")

    def top_feat(m):
        r = win_rows[min(first[m], len(win_rows) - 1)]
        cols = [i for i, f in enumerate(FEATS) if MOD_OF[f] == MODS[m]]
        zc = KIN["full"][r, len(FEATS): 2 * len(FEATS)][cols]
        i = int(np.argmax(np.abs(zc)))
        return f"{FEATS[cols[i]]} {zc[i]:+.1f}σ"
    steps = [f"{MODS[m]} drift began on {when(m)} ({top_feat(m)})" for m in order if first[m] < 10 ** 6]
    links = [f"{MODS[i]}→{MODS[j]} (Granger p={P[i, j]:.3f})" for i, j in sorted(edges, key=lambda e: first[e[0]])
             if P[i, j] < GRANGER_ALPHA]
    txt = f"User {u}: trigger = {MODS[trig]}. " + "; then ".join(steps) + "."
    if links:
        txt += " Causal links: " + ", ".join(links) + "."
    elif len([m for m in order if first[m] < 10 ** 6]) >= 2:
        txt += " No significant Granger link: the sequence is temporal only."
    if sig_txt:
        txt += " " + sig_txt
    if lead is not None:
        txt += (f" First alert {lead} days before onset." if lead > 0 else
                " First alert on the day of onset." if lead == 0 else f" First alert {-lead} days after onset.")
    return txt


def signature_library(model, X, tr_rows, seed):
    """Pre-incident drift signatures: k-means prototypes of training-insider embeddings (pre-onset + attack)."""
    ins_rows = [r for r in tr_rows[is_ins_d[tr_rows]]
                if onset_d[U_d[r]] - PRE_DAYS <= dd["dayn"].values[r] <= end_d[U_d[r]]]
    ben = tr_rows[~is_ins_d[tr_rows]]
    ben = np.random.default_rng(seed).choice(ben, min(len(ben), 5000), replace=False)
    if len(ins_rows) < SIG_K:
        return None
    ins_rows = np.array(ins_rows)
    zi = predict(model, X, ins_rows, emb=True)[2]
    zb = predict(model, X, ben, emb=True)[2]
    nrm = lambda a: a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-9)
    km = KMeans(SIG_K, n_init=5, random_state=seed).fit(nrm(zi))
    lab = km.labels_
    scen = pd.Series([scenario_of.get(U_d[r]) for r in ins_rows])
    proto_scen = [scen[lab == k].mode()[0] if (lab == k).any() else None for k in range(SIG_K)]
    kb = KMeans(16, n_init=3, random_state=seed).fit(nrm(zb))
    return dict(C=nrm(km.cluster_centers_), scen=proto_scen, Cb=nrm(kb.cluster_centers_), nrm=nrm)


def match_signature(lib, z):
    z = lib["nrm"](z[None])[0]
    s = lib["C"] @ z
    k = int(np.argmax(s))
    return k, lib["scen"][k], float(s[k] - (lib["Cb"] @ z).max())


@torch.no_grad()
def masked_drop(model, X, r, groups_idx, gnames, mods_to_mask):
    """Faithfulness (v1.1): drop of the ALERT score max(p_det, p_pred) and of the early-warning score p_pred
    when one modality's channels are masked (set to 0 = 'no deviation from the user's normal')."""
    x, pad = gather_d(X, np.array([r]))
    def sc(xx):
        d, p, _, _ = model(T_(xx), T_(pad))
        d, p = torch.sigmoid(d).item(), torch.sigmoid(p).item()
        return max(d, p), p
    base, base_p = sc(x)
    out = {}
    for m in mods_to_mask:
        if MODS[m] not in gnames:
            continue
        xm = x.copy()
        xm[..., groups_idx[gnames.index(MODS[m])]] = 0.0
        a, p = sc(xm)
        out[m] = (base - a, base_p - p)
    return base, out
