data = load_release(DATA_DIR, ANSWERS_DIR, RELEASE, USE_HTTP, None, CACHE)
psych = data["psych"]
count_cols, hour_cols = data["count_cols"], data["hour_cols"]
FEATS = count_cols + hour_cols
MOD_OF = {c: modality_of(c) for c in FEATS}
MODS = [m for m in MODALITIES if any(v == m for v in MOD_OF.values())]

# ---------- weekly table + Paper 1 windows (identical construction) ----------
wk = weekly_table(data)
wk = wk[wk["user"].isin(psych.index)].reset_index(drop=True)
_ins = wk[wk["mal"] == 1].groupby("user")["week"].agg(["min", "max"])
insiders_wk = {u: (int(r["min"]), int(r["max"])) for u, r in _ins.iterrows()}
onset_wk = {u: v[0] for u, v in insiders_wk.items()}
scenario_of = data["insiders"].set_index("user")["scenario"].to_dict()


def build_windows(wk, T, H, onset_week):            # Paper 1, unchanged
    users, weeks, mal = wk["user"].values, wk["week"].values, wk["mal"].values
    starts, ends, y_det, y_pred, m_pred = [], [], [], [], []
    bounds = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        on = onset_week.get(users[a])
        for e in range(a + 1, b):
            starts.append(max(a, e - T + 1)); ends.append(e); y_det.append(mal[e])
            if on is None:
                y_pred.append(0); m_pred.append(1)
            else:
                d = on - weeks[e]
                y_pred.append(int(1 <= d <= H)); m_pred.append(int(d >= 1))
    ends = np.array(ends)
    return dict(start=np.array(starts), end=ends, y_det=np.array(y_det, np.float32),
                y_pred=np.array(y_pred, np.float32), m_pred=np.array(m_pred, np.float32),
                user=users[ends], week=weeks[ends])


W = build_windows(wk, WINDOW_WK, HORIZON, onset_wk)

# ---------- daily table ---------------------------------------------------------
ud = data["ud"]
dd = ud[(ud["valid"] == 1) & ud["user"].isin(wk["user"].unique())].sort_values(["user", "day"]).reset_index(drop=True)
dd["week"] = ((dd["day"] - data["day0"]).dt.days // 7).astype(int)
dd["dayn"] = (dd["day"] - data["day0"]).dt.days.astype(int)
Xraw = np.concatenate([np.log1p(dd[count_cols].clip(lower=0).values),
                       dd[hour_cols].values / 24.0], 1).astype(np.float32)
U_d = dd["user"].values
_b = np.flatnonzero(np.r_[True, U_d[1:] != U_d[:-1]])
row_start = np.repeat(_b, np.diff(np.r_[_b, len(dd)]))          # first row of each user's span
mal_d = dd["mal"].values.astype(np.float32)
_on = dd[dd["mal"] == 1].groupby("user")["dayn"].agg(["min", "max"])
onset_d = _on["min"].to_dict(); end_d = _on["max"].to_dict()
od = dd["user"].map(onset_d).values
dist = od - dd["dayn"].values                                      # NaN for benign users
y_det_d = mal_d
y_pred_d = np.where(np.isnan(dist), 0, ((dist >= 1) & (dist <= HORIZON_DAYS))).astype(np.float32)
m_pred_d = np.where(np.isnan(dist), 1, dist >= 1).astype(np.float32)

# map each daily row to its Paper 1 weekly window (or -1 when the week has no window, i.e. a user's first week)
_wkey = pd.Series(np.arange(len(W["user"])), index=pd.MultiIndex.from_arrays([W["user"], W["week"]]))
wk_of_day = _wkey.reindex(pd.MultiIndex.from_arrays([dd["user"].values, dd["week"].values])).fillna(-1).astype(int).values

# department of every user (for the peer correction); LDAP may be missing in some releases
ldap = data["ldap"]
dept_of = (ldap["department"].astype(str) if ldap is not None and "department" in ldap else pd.Series(dtype=str)).to_dict()
dept_d = np.array([dept_of.get(u, "ALL") for u in U_d])
role_change_d = dd["role_change"].values.astype(np.int8)

print(f"user-days={len(dd):,} | users={dd.user.nunique()} | features={len(FEATS)} | modalities={MODS}")
print(f"insiders={len(onset_d)} | malicious days={int(mal_d.sum())} | weekly windows={len(W['user']):,} | "
      f"LDAP role changes={int(role_change_d.sum())}")
print("insiders per scenario:", pd.Series({u: scenario_of.get(u) for u in onset_d}).value_counts().to_dict())
