data = load_release(DATA_DIR, ANSWERS_DIR, RELEASE, USE_HTTP, None, CACHE)
psych = data["psych"]
wk = weekly_table(data)
wk = wk[wk["user"].isin(psych.index)].reset_index(drop=True)
count_cols, hour_cols = data["count_cols"], data["hour_cols"]
_ins = wk[wk["mal"] == 1].groupby("user")["week"].agg(["min", "max"])
insiders_wk = {u: (int(r["min"]), int(r["max"])) for u, r in _ins.iterrows()}
onset = {u: v[0] for u, v in insiders_wk.items()}
scenario_of = data["insiders"].set_index("user")["scenario"].to_dict()
print(f"user-weeks={len(wk):,} | users={wk.user.nunique()} | insiders={len(insiders_wk)} | malicious weeks={int(wk.mal.sum())}")
print("insiders per scenario:", pd.Series({u: scenario_of.get(u) for u in insiders_wk}).value_counts().to_dict())
