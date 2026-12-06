NET = "CausalDrift-Net"
FINAL_H = "CausalDrift-H (FINAL MODEL)"
OPEN_H = "CausalDrift-H + label-free drift (open-set)"
GB_KIN, IF_KIN = "GBDT (kinematic features)", "Isolation Forest (kinematic features)"

full_groups, full_gnames = groups_for(KIN_MOD)
net_configs = {NET: dict(X="full", make=lambda c: CausalDriftNet(full_groups), groups=(full_groups, full_gnames))}
ABL = {
    "abl: state only (no kinematics)":       dict(X="full", types=["z", "zc"]),
    "abl: no velocity / acceleration":       dict(X="full", types=["z", "zc", "S7", "S28"]),
    "abl: single scale (7-day)":             dict(X="full", types=["z", "zc", "S7", "V7", "A7"]),
    "abl: static baseline":                  dict(X="static"),
    "abl: no gating / role reset / dept.":   dict(X="plain"),
    "abl: no cross-modal attention":         dict(X="full", flat=True),
    "abl: GRU instead of TCN":               dict(X="full", gru=True),
}
if ABLATION_SET == "core":
    ABL = {k: v for k, v in ABL.items() if k in ["abl: state only (no kinematics)", "abl: no velocity / acceleration",
                                                 "abl: no gating / role reset / dept.", "abl: no cross-modal attention"]}
if RUN_ABLATIONS:
    for name, a in ABL.items():
        if a.get("gru"):
            net_configs[name] = dict(X=a["X"], make=lambda c: RecurrentClf(c, "gru"))
        elif a.get("flat"):
            g = [np.flatnonzero(KIN_MOD != "zzz")]
            net_configs[name] = dict(X=a["X"], make=(lambda g: lambda c: CausalDriftNet(g, cross=False))(g))
        else:
            g, gn = groups_for(KIN_MOD, a.get("types"), KIN_TYPE) if a.get("types") else (full_groups, full_gnames)
            net_configs[name] = dict(X=a["X"], make=(lambda g: lambda c: CausalDriftNet(g))(g), groups=(g, gn))
STATE_COLS = np.flatnonzero(np.isin(KIN_TYPE, ["z", "zc", "D", "ctx"]))

res_path = f"{OUT}/results_per_fold.csv"
rows = pd.read_csv(res_path).to_dict("records") if (RESUME and os.path.exists(res_path)) else []
extra = {k: (pd.read_csv(f"{OUT}/{k}.csv").to_dict("records") if (RESUME and os.path.exists(f"{OUT}/{k}.csv")) else [])
         for k in ["attribution", "coupling", "narratives", "signatures", "faithfulness", "role_change", "modality_weights"]}
pred_dump = []


def hybrid(a, b):
    return (0.5 * (rk(a[0], a[0]) + rk(b[0], b[0])), 0.5 * (rk(a[1], a[1]) + rk(b[1], b[1])),
            0.5 * (rk(a[2], a[0]) + rk(b[2], b[0])), 0.5 * (rk(a[3], a[1]) + rk(b[3], b[1])))


def run_fold(key, tr_u, va_u, te_u, seed):
    """Train and evaluate every method on one split. key = dict(seed, fold[, held_out_scenario])."""
    tr, va, te = rows_of(tr_u), rows_of(va_u), rows_of(te_u)
    _SUMMARY_CACHE.clear()
    scores, models = {}, {}
    for name, cfg in net_configs.items():
        t = time.time()
        X = KIN[cfg["X"]]
        m = train_sup(lambda: cfg["make"](X.shape[1]), X, tr, va, seed)
        scores[name] = (*predict(m, X, va), *predict(m, X, te))
        if name == NET:
            models[NET] = m
        else:
            del m
        print(f"  {name:42s} {time.time() - t:5.0f}s")
    gk = train_gbdt(KIN["full"], tr, va, te, seed); scores[GB_KIN] = gk
    gr = train_gbdt(RAW, tr, va, te, seed); scores["Baseline: GBDT (raw)"] = gr
    scores[IF_KIN] = train_iforest(KIN["full"], tr, va, te, seed)
    # GBDT partner of the hybrid chosen on VALIDATION users only (as in Paper 1)
    gsel = max([GB_KIN, "Baseline: GBDT (raw)"], key=lambda k: np.nan_to_num(_daily_val_score(va, scores[k][0], scores[k][1]), nan=-1))
    scores[FINAL_H] = hybrid(scores[NET], scores[gsel])
    scores[OPEN_H] = tuple(0.5 * (a + b) for a, b in zip(scores[FINAL_H], scores[IF_KIN]))
    if RUN_ABLATIONS and "abl: state only (no kinematics)" in scores:
        Xs = KIN["full"][:, STATE_COLS]
        scores["Hybrid: state only (no kinematics)"] = hybrid(scores["abl: state only (no kinematics)"],
                                                            train_gbdt(Xs, tr, va, te, seed))
    if RUN_BASELINES:
        t = time.time()
        scores["Baseline: Isolation Forest (raw)"] = train_iforest(RAW, tr, va, te, seed)
        if RUN_DEEP_BASELINES:
            for name, mk in [("Baseline: LSTM (raw)", lambda c: RecurrentClf(c, "lstm")),
                             ("Baseline: CNN-LSTM (raw)", lambda c: RecurrentClf(c, "cnnlstm")),
                             ("Baseline: Transformer (raw)", lambda c: TransformerClf(c))]:
                m = train_sup(lambda: mk(RAW.shape[1]), RAW, tr, va, seed)
                scores[name] = (*predict(m, RAW, va), *predict(m, RAW, te)); del m
            ae = train_ae(RAW, tr, seed)
            av, at = ae_score(ae, RAW, va), ae_score(ae, RAW, te); del ae
            scores["Baseline: LSTM autoencoder (raw)"] = (rk(av, av), rk(av, av), rk(at, av), rk(at, av))
            scores["Hybrid baseline: Transformer + GBDT (raw)"] = hybrid(scores["Baseline: Transformer (raw)"], gr)
        print(f"  baselines {time.time() - t:5.0f}s")

    thr_final, wk_final = None, None
    for name, (dv, pv, dt, pt) in scores.items():
        r, thr, wkp = score_and_evaluate(va, te, dv, pv, dt, pt)
        rows.append(dict(**key, method=name, **r, **({"gbdt_partner": gsel} if name == FINAL_H else {})))
        if name == FINAL_H:
            thr_final, wk_final = thr, wkp
            kt, wd, wp = wkp
            pred_dump.append(pd.DataFrame(dict(**key, user=W["user"][kt], week=W["week"][kt], y_det=W["y_det"][kt],
                                               y_pred=W["y_pred"][kt], m_pred=W["m_pred"][kt], p_det=wd, p_pred=wp, thr=thr)))
        if name in (NET, "abl: no gating / role reset / dept.", FINAL_H):
            role_change_alerts(key, name, wkp, thr)
    fin = [r for r in rows if r["method"] == FINAL_H and all(r.get(k) == v for k, v in key.items())][-1]
    print(f"  {FINAL_H}: detPR={fin['det_auprc']:.3f} recall@1%={fin['det_recall_at_1pct_fpr']:.3f} "
          f"insiders={fin['user_detection_rate']:.2f} lead={fin['mean_lead_days_daily']:.1f}d")
    attribution_for_fold(key, models[NET], tr, te, tr_u, scores[FINAL_H], thr_final, seed)
    del models


def role_change_alerts(key, name, wkp, thr):
    kt, wd, wp = wkp
    ev = data["role_events"]
    if not len(ev):
        return
    alert = np.maximum(wd, wp) > thr
    users, weeks = W["user"][kt], W["week"][kt]
    ben = ~np.isin(users, list(insiders_wk))
    evw = {(u, int((d - data["day0"]).days // 7)) for u, d in zip(ev["user"], ev["date"])}
    after = np.array([any((u, w - k) in evw for k in range(5)) for u, w in zip(users, weeks)])
    extra["role_change"].append(dict(**key, method=name, n_weeks_after=int((after & ben).sum()),
                                     fpr_after_role_change=alert[after & ben].mean() if (after & ben).any() else np.nan,
                                     fpr_other_weeks=alert[~after & ben].mean() if (~after & ben).any() else np.nan))


def attribution_for_fold(key, model, tr, te, tr_u, final_scores, thr, seed):
    Q, qm = drift_thresholds(tr), mod_thresholds(tr)
    thr_m = np.ones(len(MODS))
    VARIANTS = {"": lambda rr: drift_mod(rr, qm),            # primary (v1): modality-level thresholds
                "-feat": lambda rr: drift_attr(rr, Q)}       # ablation (v1.1): feature-normalised
    prior = prior_explainer([u for u in tr_u if u in onset_d])
    lib = signature_library(model, KIN["full"], tr, seed)
    gi = full_gnames
    mod_cols = [gi.index(m) for m in MODS if m in gi]
    dt = final_scores[2]; pt = final_scores[3]
    alert_d = np.maximum(dt, pt) > thr
    te_ins = [u for u in np.unique(U_d[te]) if u in onset_d]
    dayn_all = dd["dayn"].values
    for u in te_ins:
        ur = te[U_d[te] == u]
        on, en = onset_d[u], end_d[u]
        al = ur[alert_d[np.isin(te, ur)] & (dayn_all[ur] >= on - HORIZON_DAYS) & (dayn_all[ur] <= en)]
        r_star = int(al.min()) if len(al) else None
        lead = int(on - dayn_all[r_star]) if r_star is not None else None
        wins = {"retrospective": ur[(dayn_all[ur] >= on - PRE_DAYS) & (dayn_all[ur] <= min(en, on + 90))]}
        if r_star is not None:
            wins["at-alert"] = np.arange(max(row_start[r_star], r_star - L_DAYS + 1), r_star + 1)
        for wname, wr in wins.items():
            if len(wr) < 3 * GRANGER_LAG + 6:
                continue
            _, _, Z, Bt = predict(model, KIN["full"], wr, emb=True)
            beta_w = Bt[:, mod_cols]
            expl, P, first = explain(VARIANTS[""](wr), thr_m, beta_w, len(wr) - 1)
            ef, _, _ = explain(VARIANTS["-feat"](wr), thr_m)
            expl.update({f"{k}-feat": v for k, v in ef.items()})
            if prior is not None:
                expl["Prior"] = prior
            for meth, pred in expl.items():
                sc = score_expl(u, pred)
                if sc:
                    extra["attribution"].append(dict(**key, user=u, scenario=scenario_of.get(u), window=wname,
                                                     explainer=meth, **sc))
            if wname == "at-alert" or (wname == "retrospective" and r_star is None):
                sig_txt, k, sc_, sim = "", None, None, np.nan
                if lib is not None:
                    k, sc_, sim = match_signature(lib, Z[-1])
                    sig_txt = f"Nearest drift signature #{k} (learned from scenario-{sc_} insiders), margin {sim:+.2f}."
                    extra["signatures"].append(dict(**key, user=u, true_scenario=scenario_of.get(u), nearest=k,
                                                    nearest_scenario=sc_, margin=sim, detected=r_star is not None))
                extra["narratives"].append(dict(**key, user=u, scenario=scenario_of.get(u), window=wname,
                                                lead_days=lead, text=narrative(u, expl["CMAN"], P, first, wr, thr_m, sig_txt, lead),
                                                true_order=TRUE_TXT.get(u, "")))
                extra["modality_weights"].append(dict(**key, user=u, **{MODS[i]: float(beta_w[-1, j]) for j, i in
                                                                       enumerate([MODS.index(m) for m in gi if m in MODS])}))
            if wname == "at-alert":
                trig, order, edges, inv = expl["CMAN"]
                if trig is not None and len(inv) >= 2:
                    base, drops = masked_drop(model, KIN["full"], r_star, full_groups, gi, sorted(inv))
                    others = [v for m, v in drops.items() if m != trig]
                    if trig in drops and others:
                        oa, op = [o[0] for o in others], [o[1] for o in others]
                        extra["faithfulness"].append(dict(**key, user=u, lead_days=lead, base=base,
                                                          drop_trigger=drops[trig][0], drop_others_mean=float(np.mean(oa)),
                                                          trigger_largest=float(drops[trig][0] >= max(oa)),
                                                          drop_trigger_pred=drops[trig][1], drop_others_pred=float(np.mean(op)),
                                                          trigger_largest_pred=float(drops[trig][1] >= max(op))))
    for vname, dfn in VARIANTS.items():
        for c in coupling_analysis(te, dfn, seed):
            extra["coupling"].append(dict(**key, variant="primary" if vname == "" else "feature-normalised", **c))


def save_all():
    pd.DataFrame(rows).to_csv(res_path, index=False)
    for k, v in extra.items():
        if v:
            pd.DataFrame(v).to_csv(f"{OUT}/{k}.csv", index=False)
    if pred_dump:
        f = f"{OUT}/FINAL_test_weekly_predictions.csv.gz"
        old = pd.read_csv(f) if (RESUME and os.path.exists(f)) else None
        pd.concat(([old] if old is not None else []) + pred_dump, ignore_index=True).drop_duplicates() \
          .to_csv(f, index=False)
        pred_dump.clear()


done = {(r.get("held_out_scenario", -1), r["seed"], r["fold"]) for r in rows if r["method"] == FINAL_H}
_t_runs = []


def _eta(n_total):
    left = n_total - len(done) - len(_t_runs)
    if _t_runs:
        m = np.mean(_t_runs) / 60
        print(f"  run took {_t_runs[-1] / 60:.1f} min | about {left} runs left, ~{left * m / 60:.1f} h at this pace")
users_all = np.array(sorted(wk["user"].unique()))
y_user = np.isin(users_all, list(insiders_wk)).astype(int)
if REPORT_ONLY:
    print("REPORT_ONLY: training skipped")
elif MODE == "standard":
    for seed in SEEDS:
        skf = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
        for fold, (tru, teu) in enumerate(skf.split(users_all, y_user)):
            if (-1, seed, fold) in done:
                print(f"seed {seed} fold {fold}: done, skipped"); continue
            tr_u, va_u = train_test_split(users_all[tru], test_size=0.15, stratify=y_user[tru], random_state=seed)
            print(f"\n=== seed {seed} fold {fold} | {RELEASE} ===")
            t_run = time.time()
            run_fold(dict(seed=seed, fold=fold), tr_u, va_u, users_all[teu], seed)
            save_all(); _t_runs.append(time.time() - t_run); _eta(len(SEEDS) * FOLDS)
else:
    ins_scen = pd.Series({u: scenario_of.get(u) for u in insiders_wk})
    SCENARIOS = [s for s, n in ins_scen.value_counts().sort_index().items() if n >= 2]
    if LOSO_SCENARIOS:
        SCENARIOS = [s for s in SCENARIOS if s in LOSO_SCENARIOS]
    benign_users = np.array(sorted(u for u in users_all if u not in insiders_wk))
    print("held-out scenarios:", SCENARIOS)
    for s_out in SCENARIOS:
        test_ins = ins_scen.index[ins_scen == s_out].values
        train_ins = ins_scen.index[ins_scen != s_out].values
        for seed in SEEDS:
            kf = KFold(FOLDS, shuffle=True, random_state=seed)
            for fold, (b_tr, b_te) in enumerate(kf.split(benign_users)):
                if (s_out, seed, fold) in done:
                    continue
                pool = np.r_[benign_users[b_tr], train_ins]
                ypool = np.r_[np.zeros(len(b_tr)), np.ones(len(train_ins))].astype(int)
                tr_u, va_u = train_test_split(pool, test_size=0.15, stratify=ypool, random_state=seed)
                print(f"\n=== held-out scenario {s_out} | seed {seed} fold {fold} ===")
                t_run = time.time()
                run_fold(dict(held_out_scenario=s_out, seed=seed, fold=fold), tr_u, va_u,
                         np.r_[benign_users[b_te], test_ins], seed)
                save_all(); _t_runs.append(time.time() - t_run); _eta(len(SCENARIOS) * len(SEEDS) * FOLDS)
save_all()
print(f"\nexperiment finished in {(time.time() - T0) / 60:.1f} min")
