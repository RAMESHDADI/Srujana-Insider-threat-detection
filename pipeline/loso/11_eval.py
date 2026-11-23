def evaluate(te, pdet, ppred, thr):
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
    r["mean_lead_days"] = 7 * float(np.mean(leads)) if leads else np.nan   # >0 before onset, <0 after
    r["pct_insiders_flagged_>=1wk_early"] = sum(l >= 1 for l in leads) / max(len(ins_test), 1)
    return r, leads


def threshold_from_val(va, pdet, ppred):
    ben = ~np.isin(W["user"][va], list(insiders_wk))
    s = np.maximum(pdet, ppred)[ben]
    return float(np.quantile(s, 1 - TARGET_FPR)) if len(s) else 0.5


def flat(Xm, idx):
    x, _, _ = gather(Xm, None, W, idx, WINDOW)
    return np.concatenate([x[:, -1], x.mean(1), x.max(1)], 1)


def run_baselines(Xraw, Xctx, tr, va, te, seed, Xsd=None):
    out = {}
    ben_tr = tr[~np.isin(W["user"][tr], list(insiders_wk))]
    sub = np.random.default_rng(seed).choice(ben_tr, min(len(ben_tr), 40000), replace=False)
    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(flat(Xraw, sub))
    sv, st = -iso.score_samples(flat(Xraw, va)), -iso.score_samples(flat(Xraw, te))
    rk = lambda a: np.searchsorted(np.sort(sv), a) / len(sv)
    out["Baseline: IsolationForest (behaviour)"] = (rk(sv), rk(sv), rk(st), rk(st))
    gb_inputs = [("Baseline: GBDT (raw behaviour)", Xraw), ("Baseline: GBDT (all proposed features)", Xctx)]
    if Xsd is not None:
        gb_inputs.append(("Baseline: GBDT (raw + semantic drift)", Xsd))
    for name, Xm in gb_inputs:
        Ftr, Fva, Fte = flat(Xm, tr), flat(Xm, va), flat(Xm, te)
        preds = []
        for key, mk in [("y_det", None), ("y_pred", "m_pred")]:
            m = np.ones(len(tr), bool) if mk is None else W[mk][tr] == 1
            y = W[key][tr][m]
            if y.sum() < 2:
                preds += [np.zeros(len(va)), np.zeros(len(te))]; continue
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05,
                                                 class_weight="balanced", random_state=seed).fit(Ftr[m], y)
            preds += [clf.predict_proba(Fva)[:, 1], clf.predict_proba(Fte)[:, 1]]
        out[name] = (preds[0], preds[2], preds[1], preds[3])
    return out
