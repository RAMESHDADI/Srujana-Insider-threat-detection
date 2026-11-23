G = ["raw", "peer", "self", "mismatch"]
drop = lambda g: [x for x in G if x != g]
PROPOSED = "PS-PEW-SemOT (proposed)"
HYBRID = "PS-PEW-SemOT + GBDT hybrid (proposed-H)"
FINAL = "SemDrift-HEW Transformer (final, lean)"
FINAL_H = "SemDrift-HEW hybrid (FINAL MODEL)"
configs = {PROPOSED: dict(groups=G, peer="pers", sem="full", fusion="dual"),
           # FINAL lean model, chosen on r4.2 development results and FIXED before the r5.2 confirmation run:
           # behaviour (raw + same-week global peer deviation + self-history), general-purpose encoder,
           # dense semantic drift (C6b), dual-stream fusion, no personality conditioning.
           FINAL: dict(groups=["raw", "peer", "self"], peer="glob", sem="finalDense", fusion="dual", static=False)}
if RUN_ABLATIONS:
    configs.update({
        "abl C1: global peers":            dict(groups=G, peer="glob", sem="full", fusion="dual"),
        "abl C1: role peers":              dict(groups=G, peer="role", sem="full", fusion="dual"),
        "abl C2: no peer deviation":       dict(groups=drop("peer"), peer="pers", sem="full", fusion="dual"),
        "abl C3: no trait mismatch":       dict(groups=drop("mismatch"), peer="pers", sem="full", fusion="dual"),
        "abl: no self-history":            dict(groups=drop("self"), peer="pers", sem="full", fusion="dual"),
        "abl C5: frozen encoder (no PCDA)": dict(groups=G, peer="pers", sem="frozen", fusion="dual"),
        "abl C6a: no sparse EVT novelty":  dict(groups=G, peer="pers", sem="noSparse", fusion="dual"),
        "abl C6b: no dense OT drift":      dict(groups=G, peer="pers", sem="noDense", fusion="dual"),
        "abl C6: no text at all":          dict(groups=G, peer="pers", sem=None, fusion="none"),
        "abl C7: early-concat fusion":     dict(groups=G, peer="pers", sem="full", fusion="concat"),
        "abl C7: no FiLM (traits concat)": dict(groups=G, peer="pers", sem="full", fusion="dual", film=False),
        "abl C7: no personality input":    dict(groups=G, peer="pers", sem="full", fusion="dual", static=False),
    })
    if "frozen" not in SEM_VARIANTS:
        configs.pop("abl C5: frozen encoder (no PCDA)")
    if ABLATION_SET == "core":
        core = [PROPOSED, FINAL, "abl C1: global peers", "abl C1: role peers", "abl C5: frozen encoder (no PCDA)",
                "abl C6: no text at all", "abl C6a: no sparse EVT novelty", "abl C6b: no dense OT drift",
                "abl C7: no personality input"]
        configs = {k: v for k, v in configs.items() if k in core}
peer_map = {"pers": zp_pers, "role": zp_role, "glob": zp_glob}

users_all = np.array(sorted(wk["user"].unique()))
y_user = np.isin(users_all, list(insiders_wk)).astype(int)
in_ = lambda U: np.flatnonzero(np.isin(W["user"], U))
rows, pred_dump, lead_dump, perm_rows, hyb_dump = [], [], [], [], []
res_path = f"{OUT}/results_per_fold.csv"

for seed in SEEDS:
    skf = StratifiedKFold(FOLDS, shuffle=True, random_state=seed)
    for fold, (tru, teu) in enumerate(skf.split(users_all, y_user)):
        tr_u, va_u = train_test_split(users_all[tru], test_size=0.15, stratify=y_user[tru], random_state=seed)
        tr, va, te = in_(tr_u), in_(va_u), in_(users_all[teu])
        mis = MismatchModel().fit(raw, wk, traits_std, tr_u).transform(raw, wk, traits_std)   # fold-internal C3
        blocks = {"raw": raw, "self": zs, "mismatch": mis}
        fold_scores = {}
        for name, cfg in configs.items():
            parts = [peer_map[cfg["peer"]] if g == "peer" else blocks[g] for g in cfg["groups"]]
            Xb = np.concatenate([p.values for p in parts], 1).astype(np.float32)
            Xs = SEM_VARIANTS[cfg["sem"]] if cfg["sem"] else None
            t = time.time()
            model = train_model(cfg, Xb, Xs, S_win, W, tr, va, seed)
            pdv, ppv, _ = predict(model, Xb, Xs, S_win, W, va)
            pdt, ppt, gte = predict(model, Xb, Xs, S_win, W, te)
            thr = threshold_from_val(va, pdv, ppv)
            r, leads = evaluate(te, pdt, ppt, thr)
            rows.append(dict(method=name, seed=seed, fold=fold, **r))
            fold_scores[name] = (pdv, ppv, pdt, ppt)
            print(f"s{seed} f{fold} {name:36s} detPR={r['det_auprc']:.3f} predPR={r['pred_auprc']:.3f} "
                  f"userDR={r['user_detection_rate']:.2f} lead={r['mean_lead_days']:.1f}d ({time.time() - t:.0f}s)")
            if name == FINAL:
                pred_dump.append(pd.DataFrame(dict(seed=seed, fold=fold, user=W["user"][te], week=W["week"][te],
                                                   y_det=W["y_det"][te], y_pred=W["y_pred"][te],
                                                   m_pred=W["m_pred"][te], p_det=pdt, p_pred=ppt,
                                                   gate_behaviour=gte, thr=thr)))
                lead_dump += [dict(seed=seed, fold=fold, lead_weeks=l) for l in leads]
            if name == PROPOSED and seed == SEEDS[0]:          # group permutation importance (full model)
                base = val_score(W, te, pdt, ppt)
                rng = np.random.default_rng(seed)
                off = 0
                for g, p in zip(cfg["groups"], parts):
                    Xp = Xb.copy(); cols = slice(off, off + p.shape[1])
                    Xp[:, cols] = Xp[rng.permutation(len(Xp)), cols]
                    perm_rows.append(dict(fold=fold, group=f"behaviour:{g}",
                                          delta_auprc=base - val_score(W, te, *predict(model, Xp, Xs, S_win, W, te)[:2])))
                    off += p.shape[1]
                Xsp = Xs[rng.permutation(len(Xs))]
                perm_rows.append(dict(fold=fold, group="semantic stream (C5+C6)",
                                      delta_auprc=base - val_score(W, te, *predict(model, Xb, Xsp, S_win, W, te)[:2])))
                Sp = S_win[rng.permutation(len(S_win))]
                perm_rows.append(dict(fold=fold, group="personality (static)",
                                      delta_auprc=base - val_score(W, te, *predict(model, Xb, Xs, Sp, W, te)[:2])))
            del model
        if RUN_BASELINES:
            Xraw = raw.values.astype(np.float32)
            Xctx = np.concatenate([raw.values, zp_pers.values, mis.values, SEM_VARIANTS["full"]], 1).astype(np.float32)
            Xsd = np.concatenate([raw.values, zp_glob.values, SEM_VARIANTS["finalDense"]], 1).astype(np.float32)
            bl = run_baselines(Xraw, Xctx, tr, va, te, seed, Xsd)
            # Hybrid: rank-average of the dual-stream Transformer and GBDT on the same proposed features
            rk = lambda x, ref: np.searchsorted(np.sort(ref), x) / max(len(ref), 1)
            # pick the GBDT variant with the better validation AUC-PR (validation users only, no test peeking)
            gb = max(["Baseline: GBDT (raw behaviour)", "Baseline: GBDT (all proposed features)",
                      "Baseline: GBDT (raw + semantic drift)"],
                     key=lambda k: np.nan_to_num(val_score(W, va, bl[k][0], bl[k][1]), nan=-1))
            gv_d, gv_p, gt_d, gt_p = bl[gb]
            # hybrid for EVERY Transformer variant -> ablations at the level of the final model
            for cname, (pv_d, pv_p, pt_d, pt_p) in fold_scores.items():
                hname = HYBRID if cname == PROPOSED else FINAL_H if cname == FINAL else f"HYBRID | {cname}"
                bl[hname] = (0.5 * (rk(pv_d, pv_d) + rk(gv_d, gv_d)), 0.5 * (rk(pv_p, pv_p) + rk(gv_p, gv_p)),
                             0.5 * (rk(pt_d, pv_d) + rk(gt_d, gv_d)), 0.5 * (rk(pt_p, pv_p) + rk(gt_p, gv_p)))
            for name, (pdv, ppv, pdt, ppt) in bl.items():
                thr_b = threshold_from_val(va, pdv, ppv)
                r, leads_b = evaluate(te, pdt, ppt, thr_b)
                if name == FINAL_H:
                    hyb_dump.append(pd.DataFrame(dict(seed=seed, fold=fold, user=W["user"][te], week=W["week"][te],
                                                      y_det=W["y_det"][te], y_pred=W["y_pred"][te], m_pred=W["m_pred"][te],
                                                      p_det=pdt, p_pred=ppt, thr=thr_b, gbdt_used=gb)))
                rows.append(dict(method=name, seed=seed, fold=fold, **r))
                print(f"s{seed} f{fold} {name:36s} detPR={r['det_auprc']:.3f} predPR={r['pred_auprc']:.3f}")
        pd.DataFrame(rows).to_csv(res_path, index=False)          # checkpoint after every fold

res = pd.DataFrame(rows)
preds = pd.concat(pred_dump, ignore_index=True)
hpreds = pd.concat(hyb_dump, ignore_index=True) if hyb_dump else None
if hpreds is not None:
    hpreds.to_csv(f"{OUT}/FINAL_hybrid_test_predictions.csv.gz", index=False)
    print("GBDT chosen inside the final hybrid (by validation):", hpreds.groupby(["seed", "fold"]).gbdt_used.first().value_counts().to_dict())
preds.to_csv(f"{OUT}/proposed_test_predictions.csv.gz", index=False)
pd.DataFrame(lead_dump).to_csv(f"{OUT}/lead_times.csv", index=False)
pd.DataFrame(perm_rows).groupby("group")["delta_auprc"].agg(["mean", "std"]).sort_values("mean", ascending=False) \
    .to_csv(f"{OUT}/permutation_importance.csv")
print(f"\nexperiment finished in {(time.time() - T0) / 60:.1f} min")
