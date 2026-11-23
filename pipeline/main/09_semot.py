def sinkhorn(X, mx, Y, my, eps=0.05, iters=60):
    """Entropic OT cost between batched clouds. X [B,n,d], Y [B,m,d], masks bool. Uniform weights."""
    C = torch.cdist(X, Y) ** 2                                      # [B,n,m]
    la = torch.where(mx, -torch.log(mx.sum(1, keepdim=True).float()), torch.full_like(mx, -1e9, dtype=torch.float))
    lb = torch.where(my, -torch.log(my.sum(1, keepdim=True).float()), torch.full_like(my, -1e9, dtype=torch.float))
    f = torch.zeros_like(la); g = torch.zeros_like(lb)
    for _ in range(iters):
        f = -eps * torch.logsumexp(lb[:, None, :] + (g[:, None, :] - C) / eps, dim=2)
        g = -eps * torch.logsumexp(la[:, :, None] + (f[:, :, None] - C) / eps, dim=1)
    P = torch.exp(la[:, :, None] + lb[:, None, :] + (f[:, :, None] + g[:, None, :] - C) / eps)
    return (P * C).sum((1, 2))


def sinkhorn_divergence(X, mx, Y, my, bs=256):
    """Debiased Sinkhorn divergence S(a,b) = OT(a,b) - (OT(a,a)+OT(b,b))/2, batched on GPU."""
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).float().to(DEV); a = torch.from_numpy(mx[i:i + bs]).to(DEV)
        y = torch.from_numpy(Y[i:i + bs]).float().to(DEV); b = torch.from_numpy(my[i:i + bs]).to(DEV)
        s = sinkhorn(x, a, y, b) - 0.5 * (sinkhorn(x, a, x, a) + sinkhorn(y, b, y, b))
        out.append(s.clamp(min=0).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def js_div(p, q, eps=1e-8):
    p = p + eps; q = q + eps
    p /= p.sum(-1, keepdims=True); q /= q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)
    return 0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1)


def _pad(clouds, n, d):
    X = np.zeros((len(clouds), n, d), np.float32); M = np.zeros((len(clouds), n), bool)
    for i, c in enumerate(clouds):
        k = min(len(c), n); X[i, :k] = c[:k]; M[i, :k] = True
    return X, M



def reservoir(c, k, seed=0):
    """Indices of a random sample of <= k documents per (user, week)."""
    r = np.random.default_rng(seed).random(len(c["user"]))
    df = pd.DataFrame({"u": c["user"], "w": c["week"], "r": r})
    keep = df.sort_values("r").groupby(["u", "w"]).cumcount().sort_index().values < k
    return np.flatnonzero(keep)


@torch.no_grad()
def doc_scores(c, seed=0, block=2048):
    """
    C6a, document level:
      persona novelty  nov(d) = 1 - max cos(d, all documents of the SAME user on strictly earlier days)
      org rarity       rar(d) = 1 - max cos(d, reference bank of calibration documents of ALL users)
    """
    rng = np.random.default_rng(seed)
    Z = torch.from_numpy(c["z"].astype(np.float32))
    users, dayn = c["user"], c["dayn"]
    nov = np.full(len(Z), np.nan, np.float32)
    order = np.lexsort((dayn, users))
    us = users[order]
    bounds = np.flatnonzero(np.r_[True, us[1:] != us[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = order[a:b]
        Zu = Z[idx].to(DEV); du = torch.from_numpy(dayn[idx].astype(np.int64)).to(DEV)
        for i in range(0, len(idx), block):
            S = Zu[i:i + block] @ Zu.T
            S.masked_fill_(du[None, :] >= du[i:i + block, None], -2.0)
            m = S.max(1).values
            v = (1 - m).cpu().numpy()
            v[m.cpu().numpy() <= -1.5] = np.nan                 # no earlier document of this user
            nov[idx[i:i + block]] = v
    cal = np.flatnonzero(c["week"] < CALIB_WEEKS)
    ref = np.sort(rng.choice(cal, min(REF_BANK, len(cal)), replace=False)) if len(cal) else np.array([], int)
    rar = np.full(len(Z), np.nan, np.float32)
    if len(ref):
        R = Z[ref].to(DEV)
        for i in range(0, len(Z), 8192):
            S = Z[i:i + 8192].to(DEV) @ R.T
            rows = np.arange(i, min(i + 8192, len(Z)))
            pos = np.searchsorted(ref, rows)
            self_hit = (pos < len(ref)) & (ref[np.minimum(pos, len(ref) - 1)] == rows)
            if self_hit.any():                                   # exclude a document matching itself
                S[torch.from_numpy(np.flatnonzero(self_hit)).to(DEV),
                  torch.from_numpy(pos[self_hit]).to(DEV)] = -2.0
            rar[i:i + 8192] = (1 - S.max(1).values).cpu().numpy()
    return nov, rar


class EVTTail:
    """Peaks-over-threshold tail model (Generalised Pareto) fitted on calibration scores."""
    def __init__(self, v, q=NOVELTY_Q):
        v = np.sort(v[~np.isnan(v)])
        self.v, self.q = v, q
        self.u0 = np.quantile(v, q) if len(v) else 0.0
        exc = v[v > self.u0] - self.u0
        self.gpd = stats.genpareto.fit(exc, floc=0) if len(exc) > 50 else None

    def neglog10_p(self, x):
        x = np.asarray(x, float)
        p = 1 - np.searchsorted(self.v, x, side="left") / max(len(self.v), 1)
        if self.gpd is not None:
            hi = x > self.u0
            p[hi] = (1 - self.q) * stats.genpareto.sf(x[hi] - self.u0, *self.gpd)
        p = np.clip(p, 1e-12, 1)
        out = -np.log10(p)
        out[np.isnan(x)] = 0
        return out


def sparse_features(corpus, seed=0, tag=""):
    """
    C6a - sparse semantic anomaly with extreme-value aggregation. Insider text in CERT is SPARSE
    (a few wikileaks / job-board / keylogger pages or unusual emails among hundreds of normal ones),
    so weekly MEANS or whole-cloud distances dilute it. Per user-week and source:
      nov_max, nov_top3       most persona-novel documents
      evt_nov                 -log10 tail probability of nov_max under a GPD fitted on calibration docs
      exceed_n / exceed_frac  documents above the user's own calibration 95th percentile of novelty
      offhour_exceed_n        such documents created outside working hours
      rar_max, rar_top3, evt_rar  organisation-level rarity of the content
    """
    key = pd.MultiIndex.from_frame(wk[["user", "week"]])
    feats = {}
    for src, c in corpus.items():
        t = time.time()
        nov, rar = doc_scores(c, seed)
        cal = c["week"] < CALIB_WEEKS
        tail_n, tail_r = EVTTail(nov[cal]), EVTTail(rar[cal])
        df = pd.DataFrame({"user": c["user"], "week": c["week"], "nov": nov, "rar": rar,
                           "off": ((c["hour"] < WORK_START) | (c["hour"] >= WORK_END)).astype(np.int8)})
        g_thr = np.nanquantile(nov[cal], NOVELTY_Q) if np.isfinite(nov[cal]).any() else np.nanquantile(nov, NOVELTY_Q)
        ut = df[cal].groupby("user")["nov"].agg(lambda x: np.nanquantile(x, NOVELTY_Q) if x.notna().sum() >= 20 else np.nan)
        df["thr"] = df["user"].map(ut).fillna(g_thr)
        df["exc"] = (df["nov"] > df["thr"]).astype(np.float32)
        df["offexc"] = df["exc"] * df["off"]
        top3 = lambda col: df.sort_values(col, ascending=False).groupby(["user", "week"])[col].apply(
            lambda x: x.head(3).mean())
        g = df.groupby(["user", "week"])
        agg = pd.DataFrame({
            "nov_max": g["nov"].max(), "nov_top3": top3("nov"),
            "exceed_n": np.log1p(g["exc"].sum()), "exceed_frac": g["exc"].mean(),
            "offhour_exceed_n": np.log1p(g["offexc"].sum()),
            "rar_max": g["rar"].max(), "rar_top3": top3("rar")})
        agg["evt_nov"] = tail_n.neglog10_p(agg["nov_max"].values)
        agg["evt_rar"] = tail_r.neglog10_p(agg["rar_max"].values)
        agg = agg.reindex(key).fillna(0)
        for col in agg.columns:
            feats[f"{src}_sp_{col}"] = agg[col].values.astype(np.float32)
        print(f"  [{tag}] {src}: sparse novelty for {np.isfinite(nov).sum():,} docs | GPD tail "
              f"{'fitted' if tail_n.gpd is not None else 'empirical'} | {time.time() - t:.0f}s")
    return pd.DataFrame(feats, index=wk.index)


def dense_features(corpus, groups, seed=0, tag=""):
    """
    C6b - dense distributional drift (SemOT). For every user-week row and text source, on a random
    cloud of <= DOCS_PER_WEEK documents:
      ot_self   debiased Sinkhorn divergence: this week's cloud vs the user's last-4-weeks cloud
      ot_peer   debiased Sinkhorn divergence: this week's cloud vs same-personality-group cloud (same week)
      js_self / js_peer  Jensen-Shannon drift of prototype-topic histograms
      knn_nov   mean distance of each document to its nearest neighbour in the user's whole past
      entropy   topic entropy;  n_docs  log document count;  has_text flag
    plus the N_PROTO-dim prototype histogram (the semantic token of the week).
    """
    rng = np.random.default_rng(seed)
    key_row = {(u, w): i for i, (u, w) in enumerate(zip(wk["user"].values, wk["week"].values))}
    n = len(wk)
    users_arr, weeks_arr = wk["user"].values, wk["week"].values
    g_arr = wk["user"].map(groups).fillna(-1).astype(int).values
    feats, hists = {}, {}
    for src, c in corpus.items():
        t = time.time()
        res = reservoir(c, DOCS_PER_WEEK, seed)
        row = np.array([key_row.get((u, w), -1) for u, w in zip(c["user"][res], c["week"][res])])
        ok = row >= 0
        Z = c["z"][res][ok].astype(np.float32); row = row[ok]; wks = c["week"][res][ok]
        calib_m = wks < CALIB_WEEKS
        if calib_m.sum() < N_PROTO * 2:
            calib_m = np.ones(len(Z), bool)
        km = MiniBatchKMeans(N_PROTO, random_state=seed, n_init=3, batch_size=4096).fit(Z[calib_m])
        Cc = km.cluster_centers_
        D2 = np.maximum((Z ** 2).sum(1)[:, None] + (Cc ** 2).sum(1)[None] - 2 * Z @ Cc.T, 0)
        tau = np.median(D2.min(1)) + 1e-6
        Q = np.exp(-(D2 - D2.min(1, keepdims=True)) / tau); Q /= Q.sum(1, keepdims=True)

        order = np.argsort(row, kind="stable")
        row_s = row[order]
        starts = np.searchsorted(row_s, np.arange(n)); ends = np.searchsorted(row_s, np.arange(n), side="right")
        docs = [Z[order[a:b]] for a, b in zip(starts, ends)]
        has = ends > starts
        H = np.zeros((n, N_PROTO), np.float32)
        for i in np.flatnonzero(has):
            H[i] = Q[order[starts[i]:ends[i]]].mean(0)
        vc = pd.Series(1, index=pd.MultiIndex.from_arrays([c["user"], c["week"]])).groupby(level=[0, 1]).sum()
        cnt = vc.reindex(pd.MultiIndex.from_arrays([users_arr, weeks_arr])).fillna(0).values.astype(np.float32)

        # history clouds (last 4 weeks with text), JS-self, kNN novelty - per user, chronological
        hist_clouds, hist_rows, js_self, knn = [], [], np.zeros(n, np.float32), np.zeros(n, np.float32)
        bounds = np.flatnonzero(np.r_[True, users_arr[1:] != users_arr[:-1], True])
        for a, b in zip(bounds[:-1], bounds[1:]):
            prev = []
            for i in range(a, b):
                if has[i] and prev:
                    last = prev[-4:]
                    hc = np.concatenate([docs[j] for j in last])
                    hist_clouds.append(hc[rng.permutation(len(hc))[:HIST_DOCS]]); hist_rows.append(i)
                    js_self[i] = js_div(H[i], H[last].mean(0))
                    bank = np.concatenate([docs[j] for j in prev])
                    if len(bank) > BANK_DOCS:
                        bank = bank[rng.choice(len(bank), BANK_DOCS, replace=False)]
                    knn[i] = float((1 - (docs[i] @ bank.T).max(1)).mean())
                if has[i]:
                    prev.append(i)
        ot_self = np.zeros(n, np.float32)
        if hist_rows:
            X, MX = _pad([docs[i] for i in hist_rows], DOCS_PER_WEEK, Z.shape[1])
            Y, MY = _pad(hist_clouds, HIST_DOCS, Z.shape[1])
            ot_self[hist_rows] = sinkhorn_divergence(X, MX, Y, MY)

        # personality-peer clouds (same group, same week)
        gw = pd.DataFrame({"g": g_arr, "w": weeks_arr, "i": np.arange(n)})[has]
        peer_cloud, peer_hist = {}, {}
        for (gg, ww), idx in gw.groupby(["g", "w"])["i"]:
            pc = np.concatenate([docs[j] for j in idx.values])
            peer_cloud[(gg, ww)] = pc[rng.permutation(len(pc))[:HIST_DOCS]]
            peer_hist[(gg, ww)] = H[idx.values].mean(0)
        rows_p = np.flatnonzero(has)
        X, MX = _pad([docs[i] for i in rows_p], DOCS_PER_WEEK, Z.shape[1])
        Y, MY = _pad([peer_cloud[(g_arr[i], weeks_arr[i])] for i in rows_p], HIST_DOCS, Z.shape[1])
        ot_peer = np.zeros(n, np.float32); ot_peer[rows_p] = sinkhorn_divergence(X, MX, Y, MY)
        js_peer = np.zeros(n, np.float32)
        js_peer[rows_p] = js_div(H[rows_p], np.stack([peer_hist[(g_arr[i], weeks_arr[i])] for i in rows_p]))
        ent = np.where(has, -(H * np.log(H + 1e-8)).sum(1), 0).astype(np.float32)

        feats.update({f"{src}_ot_self": ot_self, f"{src}_ot_peer": ot_peer, f"{src}_js_self": js_self,
                      f"{src}_js_peer": js_peer, f"{src}_knn_nov": knn, f"{src}_entropy": ent,
                      f"{src}_n_docs": np.log1p(cnt), f"{src}_has_text": has.astype(np.float32)})
        hists[src] = H
        print(f"  [{tag}] {src}: {has.sum():,} user-weeks with text | OT pairs self={len(hist_rows):,} "
              f"peer={len(rows_p):,} | {time.time() - t:.0f}s")
    return pd.DataFrame(feats, index=wk.index).add_suffix("_dense").rename(
        columns=lambda x: x.replace("_n_docs_dense", "_n_docs").replace("_has_text_dense", "_has_text")), hists


def standardise(df):
    mu = df.mean(); sd = df.std().replace(0, 1).fillna(1)
    return ((df - mu) / sd).clip(-10, 10).fillna(0).astype(np.float32)   # label-free scaling


SEM = {}
for tag, corpus in corpora.items():
    path = os.path.join(CACHE, f"sem_v2_{RELEASE}_{tag}.pkl")
    if os.path.exists(path):
        sp, de = pickle.load(open(path, "rb"))
    else:
        sp = sparse_features(corpus, tag=tag)
        de, _ = dense_features(corpus, grp_pers, tag=tag)
        pickle.dump((sp, de), open(path, "wb"), protocol=4)
    SEM[tag] = dict(sparse=sp, dense=de)
    pd.concat([sp, de], axis=1).assign(user=wk.user.values, week=wk.week.values, mal=wk.mal.values) \
        .to_csv(f"{OUT}/c6_semantic_features_{tag}.csv.gz", index=False)

def _v(tag, parts):
    return standardise(pd.concat([SEM[tag][p] for p in parts], axis=1)).values

SEM_VARIANTS = {
    "full":     _v("pcda", ["sparse", "dense"]),
    "noSparse": _v("pcda", ["dense"]),          # C6a removed -> dense OT drift only
    "noDense":  _v("pcda", ["sparse"]),         # C6b removed -> sparse EVT novelty only
}
if "frozen" in SEM:
    SEM_VARIANTS["frozen"] = _v("frozen", ["sparse", "dense"])
# FINAL (lean) model: general-purpose encoder + dense distributional drift (C6b), fixed after r4.2 development
SEM_VARIANTS["finalDense"] = _v("frozen" if "frozen" in SEM else "pcda", ["dense"])
SEM_VARIANTS = {k: v.astype(np.float32) for k, v in SEM_VARIANTS.items()}

# ---- signal analysis for the paper: overall AUC and AUC GIVEN ACTIVITY in that source -----------
allf = pd.concat([SEM["pcda"]["sparse"], SEM["pcda"]["dense"]], axis=1)
y = wk["mal"].values
eff = []
for col in allf.columns:
    src = col.split("_")[0]
    act = allf[f"{src}_n_docs"].values > 0 if f"{src}_n_docs" in allf else np.ones(len(y), bool)
    x = allf[col].values
    a_all = roc_auc_score(y, x) if x.std() > 0 and 0 < y.sum() < len(y) else np.nan
    ya, xa = y[act], x[act]
    a_act = roc_auc_score(ya, xa) if xa.std() > 0 and 0 < ya.sum() < len(ya) else np.nan
    eff.append(dict(feature=col, branch="C6a sparse" if "_sp_" in col else "C6b dense",
                    auc_all_weeks=a_all, auc_given_activity=a_act,
                    insider_mean=x[y == 1].mean(), benign_mean=x[y == 0].mean()))
eff = pd.DataFrame(eff).sort_values("auc_given_activity", ascending=False)
eff.to_csv(f"{OUT}/c6_semantic_signal_effects.csv", index=False)
print("semantic stream dims:", {k: v.shape[1] for k, v in SEM_VARIANTS.items()})
print("top signals (AUC given activity in that source = content effect beyond volume):")
print(eff.head(12).round(3).to_string(index=False))
