miss_rows = []
for rate in MISSING_RATES:
    rng = np.random.default_rng(0)
    miss = [u for u in rng.choice(users_all, int(rate * len(users_all)), replace=False) if u in inferred.index]
    imp = traits_std.copy()
    imp.loc[miss] = tscaler.transform(inferred.loc[miss, TRAITS].values)      # C4: behaviour -> trait
    P_imp = pd.DataFrame(gmm.predict_proba(imp.values), index=imp.index)
    g_imp = pd.Series(gmm.predict(imp.values), index=imp.index)
    S_imp = pd.concat([imp, P_imp], axis=1).loc[wk["user"]].values.astype(np.float32)[W["end"]]
    zp_imp = peer_z(raw, wk["week"], wk["user"].map(g_imp))
    seed = SEEDS[0]
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for fold, (tru, teu) in enumerate(skf.split(users_all, y_user)):
        tr_u, va_u = train_test_split(users_all[tru], test_size=0.15, stratify=y_user[tru], random_state=seed)
        tr, va, te = in_(tr_u), in_(va_u), in_(users_all[teu])
        mis = MismatchModel().fit(raw, wk, imp, tr_u).transform(raw, wk, imp)
        Xb = np.concatenate([raw.values, zp_imp.values, zs.values, mis.values], 1).astype(np.float32)
        Xs = SEM_VARIANTS["full"]
        model = train_model(configs[PROPOSED], Xb, Xs, S_imp, W, tr, va, seed)
        pdv, ppv, _ = predict(model, Xb, Xs, S_imp, W, va)
        pdt, ppt, _ = predict(model, Xb, Xs, S_imp, W, te)
        r, _ = evaluate(te, pdt, ppt, threshold_from_val(va, pdv, ppv))
        miss_rows.append(dict(missing_rate=rate, fold=fold, **r))
        print(f"[C4] traits missing={rate:.0%} fold{fold} detPR={r['det_auprc']:.3f} predPR={r['pred_auprc']:.3f}")
if miss_rows:
    mr = pd.DataFrame(miss_rows)
    mr.to_csv(f"{OUT}/c4_missing_trait_robustness.csv", index=False)
    print(mr.groupby("missing_rate")[["det_auprc", "pred_auprc", "user_detection_rate"]].mean().round(4))
