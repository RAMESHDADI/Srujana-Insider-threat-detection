OFFS = np.arange(-L_DAYS + 1, 1)


def gather_d(X, idx):
    """Left-padded daily windows ending at rows idx: x [n, L, C], pad [n, L] (1 = padding)."""
    rows = idx[:, None] + OFFS[None, :]
    ok = rows >= row_start[idx][:, None]
    rows = np.where(ok, rows, row_start[idx][:, None])
    x = X[rows] * ok[..., None]
    return x.astype(np.float32), (~ok).astype(np.float32)


rows_of = lambda U: np.flatnonzero(np.isin(U_d, U))
is_ins_d = np.isin(U_d, list(onset_d))


def to_weekly(rows, s_det, s_pred):
    """Max of daily scores within each Paper 1 user-week window."""
    k = wk_of_day[rows]
    m = k >= 0
    df = pd.DataFrame({"k": k[m], "d": s_det[m], "p": s_pred[m]}).groupby("k").max()
    return df.index.values, df["d"].values, df["p"].values


def val_score(W, idx, pdet, ppred):                       # Paper 1
    m = W["m_pred"][idx] == 1
    return np.nanmean([safe_auc(W["y_det"][idx], pdet, average_precision_score),
                       safe_auc(W["y_pred"][idx][m], ppred[m], average_precision_score)])


def threshold_from_val(va, pdet, ppred):                  # Paper 1
    ben = ~np.isin(W["user"][va], list(insiders_wk))
    s = np.maximum(pdet, ppred)[ben]
    return float(np.quantile(s, 1 - TARGET_FPR)) if len(s) else 0.5


def evaluate(te, pdet, ppred, thr):                       # Paper 1
    r = {}
    yd = W["y_det"][te]; m = W["m_pred"][te] == 1
    r["det_auroc"] = safe_auc(yd, pdet, roc_auc_score)
    r["det_auprc"] = safe_auc(yd, pdet, average_precision_score)
    r["pred_auroc"] = safe_auc(W["y_pred"][te][m], ppred[m], roc_auc_score)
    r["pred_auprc"] = safe_auc(W["y_pred"][te][m], ppred[m], average_precision_score)
    alert = np.maximum(pdet, ppred) > thr
    users, weeks = W["user"][te], W["week"][te]
    is_ins = np.isin(users, list(insiders_wk))
    r["window_fpr"] = alert[~is_ins].mean() if (~is_ins).any() else np.nan
    r["det_recall_at_1pct_fpr"] = alert[yd == 1].mean() if (yd == 1).any() else np.nan
    leads, hit = [], 0
    ins_test = [u for u in np.unique(users) if u in insiders_wk]
    for u in ins_test:
        on, end = insiders_wk[u]
        mm = (users == u) & (weeks >= on - HORIZON) & (weeks <= end) & alert
        if mm.any():
            hit += 1; leads.append(on - weeks[mm].min())
    ben = [u for u in np.unique(users) if u not in insiders_wk]
    r["user_detection_rate"] = hit / max(len(ins_test), 1)
    r["user_false_alarm_rate"] = np.mean([alert[users == u].any() for u in ben]) if ben else np.nan
    r["mean_lead_days"] = 7 * float(np.mean(leads)) if leads else np.nan
    r["pct_insiders_flagged_>=1wk_early"] = sum(l >= 1 for l in leads) / max(len(ins_test), 1)
    return r, leads


def evaluate_daily(rows, sd, sp, thr):
    r = {}
    m = m_pred_d[rows] == 1
    r["det_auprc_daily"] = safe_auc(y_det_d[rows], sd, average_precision_score)
    r["pred_auprc_daily"] = safe_auc(y_pred_d[rows][m], sp[m], average_precision_score)
    alert = np.maximum(sd, sp) > thr
    leads = []
    users, dayn = U_d[rows], dd["dayn"].values[rows]
    for u in np.unique(users[is_ins_d[rows]]):
        on, end = onset_d[u], end_d[u]
        mm = (users == u) & (dayn >= on - HORIZON_DAYS) & (dayn <= end) & alert
        if mm.any():
            leads.append(on - dayn[mm].min())
    r["mean_lead_days_daily"] = float(np.mean(leads)) if leads else np.nan
    r["median_lead_days_daily"] = float(np.median(leads)) if leads else np.nan
    return r


def score_and_evaluate(rows_va, rows_te, dv, pv, dt, pt):
    """Daily scores of validation and test rows -> Paper 1 weekly metrics + daily metrics."""
    kv, wdv, wpv = to_weekly(rows_va, dv, pv)
    kt, wdt, wpt = to_weekly(rows_te, dt, pt)
    thr = threshold_from_val(kv, wdv, wpv)
    r, leads = evaluate(kt, wdt, wpt, thr)
    r.update(evaluate_daily(rows_te, dt, pt, thr))
    return r, thr, (kt, wdt, wpt)
