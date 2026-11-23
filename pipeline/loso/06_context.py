def personality_groups(psych: pd.DataFrame, max_k: int, seed: int, out: str):
    X = StandardScaler().fit_transform(psych[TRAITS].values)
    bics, models = [], []
    for k in range(2, max_k + 1):
        g = GaussianMixture(k, covariance_type="full", n_init=3, random_state=seed).fit(X)
        bics.append(g.bic(X))
        models.append(g)
    best = int(np.argmin(bics))
    gmm = models[best]
    lab = gmm.predict(X)
    sil = silhouette_score(X, lab) if len(set(lab)) > 1 else np.nan
    pd.DataFrame({"K": range(2, max_k + 1), "BIC": bics}).to_csv(f"{out}/c1_gmm_bic.csv", index=False)
    prof = psych.assign(group=lab).groupby("group")[TRAITS].mean().round(2)
    prof["n_users"] = pd.Series(lab).value_counts().sort_index().values
    prof.to_csv(f"{out}/c1_peer_group_profiles.csv")
    print(f"[C1] GMM peer groups: K={best + 2} (BIC), silhouette={sil:.3f}")
    scaler = StandardScaler().fit(psych[TRAITS].values)
    return gmm, scaler, lab


def transform_raw(wk, count_cols, hour_cols):
    R = wk[count_cols].clip(lower=0).apply(np.log1p)
    H = wk[hour_cols] / 24.0
    return pd.concat([R, H], axis=1).astype(np.float32)


def peer_z(raw: pd.DataFrame, week: pd.Series, grp: pd.Series):
    """Robust z-score vs same-week peers (median / MAD)."""
    key = [week.values, grp.values]
    med = raw.groupby(key).transform("median")
    mad = (raw - med).abs().groupby(key).transform("median") * 1.4826
    z = (raw - med) / (mad + 0.1)
    return z.clip(-10, 10).astype(np.float32)


def self_z(raw: pd.DataFrame, user: pd.Series, k: int = 4):
    """z-score vs the user's own previous k weeks (strictly past -> no leakage)."""
    g = raw.groupby(user.values)
    m = g.transform(lambda x: x.shift(1).rolling(k, min_periods=2).mean())
    s = g.transform(lambda x: x.shift(1).rolling(k, min_periods=2).std())
    z = (raw - m) / (s.fillna(0) + 0.1)
    return z.fillna(0).clip(-10, 10).astype(np.float32)


class MismatchModel:
    def fit(self, raw, wk, traits_std, train_users):
        m = wk["user"].isin(train_users) & (wk["mal"] == 0)
        prof = raw[m].groupby(wk.loc[m, "user"].values).mean()
        Xs = traits_std.loc[prof.index].values
        self.poly = PolynomialFeatures(2, include_bias=False).fit(Xs)
        self.reg = Ridge(alpha=1.0).fit(self.poly.transform(Xs), prof.values)
        res = prof.values - self.reg.predict(self.poly.transform(Xs))
        self.sd = res.std(0) + 0.05
        # explained variance of behaviour by personality (reported in paper)
        self.r2 = 1 - (res.var(0) / (prof.values.var(0) + 1e-9))
        self.cols = raw.columns
        return self

    def transform(self, raw, wk, traits_std):
        pred = self.reg.predict(self.poly.transform(traits_std.loc[wk["user"]].values))
        return pd.DataFrame(((raw.values - pred) / self.sd).clip(-10, 10),
                            columns=raw.columns, index=raw.index).astype(np.float32)


def behaviour_to_trait(raw, wk, psych, out, seed=0):
    first = wk.groupby("user")["week"].transform("min")
    m = (wk["week"] < first + 8) & (wk["mal"] == 0)          # first 8 weeks only
    prof = raw[m].groupby(wk.loc[m, "user"].values).agg(["mean", "std"]).fillna(0)
    prof.columns = [f"{a}_{b}" for a, b in prof.columns]
    users = [u for u in prof.index if u in psych.index]
    X = prof.loc[users].values
    Y = psych.loc[users, TRAITS].values
    pred = np.zeros_like(Y, dtype=float)
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        sc = StandardScaler().fit(X[tr])
        for j in range(5):
            reg = Ridge(alpha=10.0).fit(sc.transform(X[tr]), Y[tr, j])
            pred[te, j] = reg.predict(sc.transform(X[te]))
    rows = []
    for j, t in enumerate(TRAITS):
        r, p = stats.pearsonr(Y[:, j], pred[:, j])
        r2 = 1 - ((Y[:, j] - pred[:, j]) ** 2).sum() / ((Y[:, j] - Y[:, j].mean()) ** 2).sum()
        rows.append(dict(trait=t, pearson_r=r, p_value=p, R2=r2))
    pd.DataFrame(rows).to_csv(f"{out}/c4_behaviour_to_trait.csv", index=False)
    print("[C4] behaviour->trait inference:", {r["trait"]: round(r["pearson_r"], 3) for r in rows})
    return pd.DataFrame(pred, index=users, columns=TRAITS)


def hypothesis_tests(psych, insiders, out):
    df = psych.copy()
    df["insider"] = df.index.isin(insiders["user"]).astype(int)
    z = (df[TRAITS] - df[TRAITS].mean()) / df[TRAITS].std()
    rows = []
    for t in TRAITS:
        a, b = df.loc[df.insider == 1, t], df.loc[df.insider == 0, t]
        u, p = stats.mannwhitneyu(a, b) if len(a) > 1 else (np.nan, np.nan)
        d = (a.mean() - b.mean()) / df[t].std()
        rows.append(dict(trait=t, insider_mean=a.mean(), benign_mean=b.mean(), cohen_d=d, mannwhitney_p=p))
    pd.DataFrame(rows).to_csv(f"{out}/h_trait_differences.csv", index=False)
    X = pd.DataFrame({"N": z.N, "C": z.C, "A": z.A,
                      "N_x_lowC": z.N * (-z.C), "N_x_lowA": z.N * (-z.A)})
    try:
        import statsmodels.api as sm
        res = sm.Logit(df["insider"], sm.add_constant(X)).fit(disp=0)
        tab = pd.DataFrame({"coef": res.params, "p_value": res.pvalues,
                            "OR": np.exp(res.params)})
    except Exception as e:  # statsmodels missing or separation
        lr = LogisticRegression(max_iter=1000).fit(X, df["insider"])
        tab = pd.DataFrame({"coef": np.r_[lr.intercept_, lr.coef_[0]]},
                           index=["const"] + list(X.columns))
        tab["note"] = f"statsmodels unavailable ({e}); no p-values"
    tab.to_csv(f"{out}/h1_h2_logit.csv")
    aucs = []
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    if df.insider.sum() >= 5:
        for tr, te in skf.split(X, df.insider):
            lr = LogisticRegression(max_iter=1000, class_weight="balanced").fit(X.iloc[tr], df.insider.iloc[tr])
            aucs.append(roc_auc_score(df.insider.iloc[te], lr.predict_proba(X.iloc[te])[:, 1]))
    pd.DataFrame({"fold_auc": aucs}).to_csv(f"{out}/h3_personality_only_auc.csv", index=False)
    print(f"[H] personality-only AUC (H3) = {np.mean(aucs) if aucs else float('nan'):.3f}")


# ---------------- run C1-C4 + hypothesis tests --------------------------------
hypothesis_tests(psych, data["insiders"], OUT)
raw = transform_raw(wk, count_cols, hour_cols)
gmm, tscaler, _ = personality_groups(psych, MAX_K, 0, OUT)
traits_std = pd.DataFrame(tscaler.transform(psych[TRAITS].values), index=psych.index, columns=TRAITS)
post = pd.DataFrame(gmm.predict_proba(traits_std.values), index=psych.index)
grp_pers = pd.Series(gmm.predict(traits_std.values), index=psych.index)
role = data["ldap"]["role"] if data["ldap"] is not None and "role" in data["ldap"] else pd.Series("all", index=psych.index)
grp_role = pd.Series(role.reindex(psych.index).fillna("unk").astype("category").cat.codes.values, index=psych.index)
zp_pers = peer_z(raw, wk["week"], wk["user"].map(grp_pers))
zp_role = peer_z(raw, wk["week"], wk["user"].map(grp_role))
zp_glob = peer_z(raw, wk["week"], pd.Series(0, index=wk.index))
zs = self_z(raw, wk["user"])
inferred = behaviour_to_trait(raw, wk, psych, OUT)
print("behaviour channels per block:", raw.shape[1])
