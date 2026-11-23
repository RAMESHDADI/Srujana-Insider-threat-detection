FINAL = "SemDrift-HEW Transformer (final, lean)"
FINAL_NT = "FINAL Transformer without text"
PROPOSED = "PS-PEW-SemOT (proposed, full)"
FINAL_H = "SemDrift-HEW hybrid (FINAL MODEL)"
OPEN_H = "Open-set hybrid: FINAL + Isolation Forest (pre-specified)"
configs = {
    FINAL:    dict(groups=["raw", "peer", "self"], peer="glob", sem="finalDense", fusion="dual", static=False),
    FINAL_NT: dict(groups=["raw", "peer", "self"], peer="glob", sem=None, fusion="none", static=False),
    PROPOSED: dict(groups=["raw", "peer", "self", "mismatch"], peer="pers", sem="full", fusion="dual"),
}
peer_map = {"pers": zp_pers, "role": zp_role, "glob": zp_glob}
rk = lambda x, ref: np.searchsorted(np.sort(ref), x) / max(len(ref), 1)

ins_scen = pd.Series({u: scenario_of.get(u) for u in insiders_wk})
scen_counts = ins_scen.value_counts().sort_index()
SCENARIOS = [s for s, n in scen_counts.items() if n >= 2]
print("insiders per scenario:", scen_counts.to_dict(), "-> held-out scenarios:", SCENARIOS)
benign_users = np.array(sorted(u for u in wk["user"].unique() if u not in insiders_wk))
in_ = lambda U: np.flatnonzero(np.isin(W["user"], U))
rows, hyb_dump = [], []
res_path = f"{OUT}/LOSO_results_per_fold.csv"
Xsd = np.concatenate([raw.values, zp_glob.values, SEM_VARIANTS["finalDense"]], 1).astype(np.float32)
Xraw = raw.values.astype(np.float32)

for s_out in SCENARIOS:
    test_ins = ins_scen.index[ins_scen == s_out].values
    train_ins = ins_scen.index[ins_scen != s_out].values          # other scenarios only
    for seed in SEEDS:
        kf = KFold(FOLDS, shuffle=True, random_state=seed)
        for fold, (b_tr, b_te) in enumerate(kf.split(benign_users)):
            pool = np.r_[benign_users[b_tr], train_ins]
            ypool = np.r_[np.zeros(len(b_tr)), np.ones(len(train_ins))].astype(int)
            tr_u, va_u = train_test_split(pool, test_size=0.15, stratify=ypool, random_state=seed)
            te_u = np.r_[benign_users[b_te], test_ins]
            tr, va, te = in_(tr_u), in_(va_u), in_(te_u)
            mis = MismatchModel().fit(raw, wk, traits_std, tr_u).transform(raw, wk, traits_std)
            blocks = {"raw": raw, "self": zs, "mismatch": mis}
            scores = {}
            for name, cfg in configs.items():
                parts = [peer_map[cfg["peer"]] if g == "peer" else blocks[g] for g in cfg["groups"]]
                Xb = np.concatenate([p.values for p in parts], 1).astype(np.float32)
                Xs = SEM_VARIANTS[cfg["sem"]] if cfg["sem"] else None
                model = train_model(cfg, Xb, Xs, S_win, W, tr, va, seed)
                pdv, ppv, _ = predict(model, Xb, Xs, S_win, W, va)
                pdt, ppt, _ = predict(model, Xb, Xs, S_win, W, te)
                scores[name] = (pdv, ppv, pdt, ppt)
                del model
            Xctx = np.concatenate([raw.values, zp_pers.values, mis.values, SEM_VARIANTS["full"]], 1).astype(np.float32)
            bl = run_baselines(Xraw, Xctx, tr, va, te, seed, Xsd)
            # hybrids: GBDT chosen on validation users (who contain only TRAINING scenarios)
            gb = max(["Baseline: GBDT (raw behaviour)", "Baseline: GBDT (all proposed features)",
                      "Baseline: GBDT (raw + semantic drift)"],
                     key=lambda k: np.nan_to_num(val_score(W, va, bl[k][0], bl[k][1]), nan=-1))
            gv_d, gv_p, gt_d, gt_p = bl[gb]
            hyb = lambda sc: (0.5 * (rk(sc[0], sc[0]) + rk(gv_d, gv_d)), 0.5 * (rk(sc[1], sc[1]) + rk(gv_p, gv_p)),
                              0.5 * (rk(sc[2], sc[0]) + rk(gt_d, gv_d)), 0.5 * (rk(sc[3], sc[1]) + rk(gt_p, gv_p)))
            scores[FINAL_H] = hyb(scores[FINAL])
            scores["Hybrid: FINAL without text + GBDT"] = hyb(scores[FINAL_NT])
            scores["Hybrid: PS-PEW-SemOT (full) + GBDT"] = hyb(scores[PROPOSED])
            # open-set: unsupervised Isolation Forest on behaviour + semantic drift (benign training windows only)
            ben_tr = tr[~np.isin(W["user"][tr], list(insiders_wk))]
            sub = np.random.default_rng(seed).choice(ben_tr, min(len(ben_tr), 40000), replace=False)
            iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(flat(Xsd, sub))
            iv, it = -iso.score_samples(flat(Xsd, va)), -iso.score_samples(flat(Xsd, te))
            scores["Isolation Forest (behaviour + semantic drift)"] = (rk(iv, iv), rk(iv, iv), rk(it, iv), rk(it, iv))
            hv_d, hv_p, ht_d, ht_p = scores[FINAL_H]
            scores[OPEN_H] = (0.5 * (hv_d + rk(iv, iv)), 0.5 * (hv_p + rk(iv, iv)),
                              0.5 * (ht_d + rk(it, iv)), 0.5 * (ht_p + rk(it, iv)))
            scores.update({k: v for k, v in bl.items()})
            for name, (pdv, ppv, pdt, ppt) in scores.items():
                thr = threshold_from_val(va, pdv, ppv)
                r, _ = evaluate(te, pdt, ppt, thr)
                rows.append(dict(held_out_scenario=s_out, method=name, seed=seed, fold=fold,
                                 n_test_insiders=len(test_ins), **r))
                if name in (FINAL_H, OPEN_H):
                    hyb_dump.append(pd.DataFrame(dict(method=name, held_out_scenario=s_out, seed=seed, fold=fold,
                                                      user=W["user"][te], week=W["week"][te], y_det=W["y_det"][te],
                                                      p_det=pdt, p_pred=ppt, thr=thr)))
            f = pd.DataFrame(rows)
            cur = f[(f.held_out_scenario == s_out) & (f.seed == seed) & (f.fold == fold)].set_index("method")
            print(f"held-out S{s_out} s{seed} f{fold} | " + " | ".join(
                f"{m.split(' (')[0][:22]}: PR={cur.loc[m, 'det_auprc']:.3f} DR={cur.loc[m, 'user_detection_rate']:.2f}"
                for m in [FINAL_H, OPEN_H, "Baseline: GBDT (raw behaviour)", "Baseline: IsolationForest (behaviour)"]))
            f.to_csv(res_path, index=False)                            # checkpoint

res = pd.DataFrame(rows)
pd.concat(hyb_dump, ignore_index=True).to_csv(f"{OUT}/LOSO_hybrid_test_predictions.csv.gz", index=False)
print(f"\nLOSO finished in {(time.time() - T0) / 60:.1f} min")
