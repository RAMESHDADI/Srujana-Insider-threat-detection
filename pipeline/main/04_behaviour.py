# Behaviour extraction: user-day table from raw CERT logs + official ground truth
DATE_FMT = "%m/%d/%Y %H:%M:%S"
WORK_START, WORK_END = 8, 18          # working hours are [08:00, 18:00)
ORG_DOMAIN = "dtaa.com"
MODALITIES = ["logon", "device", "file", "email", "http"]

# URL keyword dictionaries (domain knowledge used widely in CERT literature,
# e.g. Le et al., IEEE TNSM 2020).  They are FEATURES, never labels.
URL_DICTS = {
    "job":   r"monster|careerbuilder|indeed|simplyhired|linkedin|jobhunt|hotjobs|craigslist|job|career|recruit|resume",
    "leak":  r"wikileaks",
    "cloud": r"dropbox|box\.com|drive\.google|onedrive|mega\.|4shared|mediafire|rapidshare|sendspace|wetransfer|cloud",
    "hack":  r"keylog|spector|spyware|hack|crack|exploit|keystroke|sniff",
}

# Fallback column names for files that ship without a header row
FALLBACK_NAMES = {
    "logon":  ["id", "date", "user", "pc", "activity"],
    "device": ["id", "date", "user", "pc", "activity"],
    "file":   ["id", "date", "user", "pc", "filename", "content"],
    "email":  ["id", "date", "user", "pc", "to", "cc", "bcc", "from", "size", "attachments", "content"],
    "http":   ["id", "date", "user", "pc", "url", "content"],
}

# Feature-name -> modality (used by Paper 2 for modality grouping)
def modality_of(col: str) -> str:
    for m in MODALITIES:
        if col.startswith(m) or (m == "device" and col.startswith("usb")):
            return m
    return "other"


# --------------------------------------------------------------------------- #
#  Low-level readers
# --------------------------------------------------------------------------- #
def _has_header(path: str) -> bool:
    with open(path, "r", errors="ignore") as fh:
        first = fh.readline().strip().lower()
    return first.startswith("id,")


def _reader(path, kind, wanted, chunksize):
    """Chunked CSV reader robust to missing headers and stray commas."""
    if _has_header(path):
        with open(path, "r", errors="ignore") as fh:
            header = fh.readline().strip().split(",")
        use = [c for c in wanted if c in header]
        return pd.read_csv(path, usecols=use, chunksize=chunksize,
                           on_bad_lines="skip", low_memory=False), use
    names = FALLBACK_NAMES[kind]
    use = [c for c in wanted if c in names]
    return pd.read_csv(path, header=None, names=names, usecols=use,
                       chunksize=chunksize, on_bad_lines="skip",
                       low_memory=False), use


def _time_cols(ch: pd.DataFrame) -> pd.DataFrame:
    ch["date"] = pd.to_datetime(ch["date"], format=DATE_FMT, errors="coerce")
    ch = ch.dropna(subset=["date"])
    ch["day"] = ch["date"].dt.normalize()
    ch["hour"] = ch["date"].dt.hour + ch["date"].dt.minute / 60.0
    dow = ch["date"].dt.dayofweek
    ch["off"] = ((ch["hour"] < WORK_START) | (ch["hour"] >= WORK_END) | (dow >= 5)).astype(np.int8)
    ch["user"] = ch["user"].astype(str)
    return ch


def _combine(parts):
    """Combine per-chunk aggregates: *_min -> min, *_max -> max, else sum."""
    df = pd.concat(parts)
    rules = {c: ("min" if c.endswith("_min") else "max" if c.endswith("_max") else "sum")
             for c in df.columns}
    return df.groupby(level=[0, 1]).agg(rules)


# --------------------------------------------------------------------------- #
#  Modality aggregators  (each returns DataFrame indexed by (user, day))
# --------------------------------------------------------------------------- #
def agg_logon(path, chunksize):
    # pass 1: primary PC per user (most-used PC), label-free
    it, _ = _reader(path, "logon", ["user", "pc", "activity"], chunksize)
    cnt = []
    for ch in it:
        ch = ch[ch["activity"].astype(str).str.lower() == "logon"]
        cnt.append(ch.groupby([ch["user"].astype(str), "pc"]).size())
    cnt = pd.concat(cnt).groupby(level=[0, 1]).sum().reset_index(name="n")
    primary = cnt.sort_values("n").drop_duplicates("user", keep="last").set_index("user")["pc"]

    it, _ = _reader(path, "logon", ["date", "user", "pc", "activity"], chunksize)
    parts = []
    for ch in it:
        ch = _time_cols(ch)
        on = ch["activity"].astype(str).str.lower().eq("logon")
        ch["on"] = on.astype(np.int8)
        ch["offon"] = (on & ch["off"].astype(bool)).astype(np.int8)
        ch["logoff"] = (~on).astype(np.int8)
        ch["otherpc"] = (on & (ch["pc"] != ch["user"].map(primary))).astype(np.int8)
        ch["h_on"] = np.where(on, ch["hour"], np.nan)
        ch["h_off"] = np.where(~on, ch["hour"], np.nan)
        g = ch.groupby(["user", "day"])
        parts.append(pd.DataFrame({
            "logon_n": g["on"].sum(),
            "logon_off_n": g["offon"].sum(),
            "logon_logoff_n": g["logoff"].sum(),
            "logon_otherpc_n": g["otherpc"].sum(),
            "logon_pcs_max": g["pc"].nunique(),
            "logon_first_min": g["h_on"].min(),
            "logon_last_max": g["h_off"].max(),
        }))
    return _combine(parts)


def agg_device(path, chunksize):
    it, _ = _reader(path, "device", ["date", "user", "pc", "activity"], chunksize)
    parts = []
    for ch in it:
        ch = _time_cols(ch)
        con = ch["activity"].astype(str).str.lower().eq("connect")
        ch["con"] = con.astype(np.int8)
        ch["offcon"] = (con & ch["off"].astype(bool)).astype(np.int8)
        g = ch.groupby(["user", "day"])
        parts.append(pd.DataFrame({
            "device_n": g["con"].sum(),
            "device_off_n": g["offcon"].sum(),
            "device_pcs_max": g["pc"].nunique(),
        }))
    return _combine(parts)


def agg_file(path, chunksize):
    wanted = ["date", "user", "pc", "filename", "activity", "to_removable_media", "from_removable_media"]
    it, use = _reader(path, "file", wanted, chunksize)
    parts = []
    for ch in it:
        ch = _time_cols(ch)
        fn = ch["filename"].astype(str).str.lower()
        ext = fn.str.extract(r"\.([a-z0-9]{1,5})$")[0].fillna("")
        ch["one"] = 1
        ch["f_off"] = ch["off"]
        ch["f_exe"] = ext.isin(["exe", "msi", "bat", "dll"]).astype(np.int8)
        ch["f_doc"] = ext.isin(["doc", "docx", "pdf", "txt", "xls", "xlsx", "ppt", "pptx"]).astype(np.int8)
        ch["f_zip"] = ext.isin(["zip", "rar", "7z", "tar", "gz"]).astype(np.int8)
        ch["f_img"] = ext.isin(["jpg", "jpeg", "png", "gif", "bmp"]).astype(np.int8)
        agg = {"file_n": ("one", "sum"), "file_off_n": ("f_off", "sum"),
               "file_exe_n": ("f_exe", "sum"), "file_doc_n": ("f_doc", "sum"),
               "file_zip_n": ("f_zip", "sum"), "file_img_n": ("f_img", "sum")}
        if "to_removable_media" in use:
            ch["f_tousb"] = ch["to_removable_media"].astype(str).str.lower().eq("true").astype(np.int8)
            ch["f_fromusb"] = ch["from_removable_media"].astype(str).str.lower().eq("true").astype(np.int8)
            agg.update({"file_tousb_n": ("f_tousb", "sum"), "file_fromusb_n": ("f_fromusb", "sum")})
        if "activity" in use:
            act = ch["activity"].astype(str).str.lower()
            ch["f_copy"] = act.str.contains("copy").astype(np.int8)
            ch["f_del"] = act.str.contains("delete").astype(np.int8)
            agg.update({"file_copy_n": ("f_copy", "sum"), "file_del_n": ("f_del", "sum")})
        parts.append(ch.groupby(["user", "day"]).agg(**agg))
    return _combine(parts)


def agg_email(path, chunksize):
    wanted = ["date", "user", "to", "cc", "bcc", "from", "size", "attachments", "activity"]
    it, use = _reader(path, "email", wanted, chunksize)
    parts = []
    for ch in it:
        if "activity" in use:  # r5+: keep only sent mails
            ch = ch[ch["activity"].astype(str).str.lower().eq("send")]
        ch = _time_cols(ch)
        n_ext = 0
        bcc_ext = 0
        for col in ["to", "cc", "bcc"]:
            if col not in use:
                continue
            s = ch[col].fillna("").astype(str)
            ext = s.str.count("@") - s.str.count("@" + re.escape(ORG_DOMAIN))
            n_ext = n_ext + ext
            if col == "bcc":
                bcc_ext = (ext > 0).astype(np.int8)
        ch["e_extrcpt"] = n_ext
        ch["e_ext"] = (ch["e_extrcpt"] > 0).astype(np.int8)
        ch["e_bccext"] = bcc_ext
        att = ch["attachments"] if "attachments" in use else 0
        num = pd.to_numeric(att, errors="coerce")
        if isinstance(num, pd.Series) and num.isna().mean() > 0.5:      # r5+: list of filenames
            s = att.fillna("").astype(str)
            num = np.where(s.str.len() > 0, s.str.count(";") + 1, 0)
        ch["e_att"] = pd.Series(num, index=ch.index).fillna(0)
        ch["e_size"] = pd.to_numeric(ch.get("size", 0), errors="coerce").fillna(0)
        ch["one"] = 1
        ch["e_extatt"] = ((ch["e_ext"] == 1) & (ch["e_att"] > 0)).astype(np.int8)
        parts.append(ch.groupby(["user", "day"]).agg(
            email_n=("one", "sum"), email_off_n=("off", "sum"),
            email_ext_n=("e_ext", "sum"), email_extrcpt_n=("e_extrcpt", "sum"),
            email_bccext_n=("e_bccext", "sum"), email_att_n=("e_att", "sum"),
            email_extatt_n=("e_extatt", "sum"), email_size_n=("e_size", "sum")))
    out = _combine(parts)
    out["email_size_n"] = np.log1p(out["email_size_n"])
    return out


def agg_http(path, chunksize, max_rows=None):
    it, _ = _reader(path, "http", ["date", "user", "url"], chunksize)
    parts, seen = [], 0
    pats = {k: re.compile(v) for k, v in URL_DICTS.items()}
    for ch in it:
        ch = _time_cols(ch)
        url = ch["url"].astype(str).str.lower()
        ch["one"] = 1
        for k, p in pats.items():
            ch["u_" + k] = url.str.contains(p).astype(np.int8)
        parts.append(ch.groupby(["user", "day"]).agg(
            http_n=("one", "sum"), http_off_n=("off", "sum"),
            http_job_n=("u_job", "sum"), http_leak_n=("u_leak", "sum"),
            http_cloud_n=("u_cloud", "sum"), http_hack_n=("u_hack", "sum")))
        seen += len(ch)
        if max_rows and seen >= max_rows:
            print(f"    [http] stopped after {seen:,} rows (--http_max_rows)")
            break
    return _combine(parts)


# --------------------------------------------------------------------------- #
#  Static data: psychometrics + LDAP
# --------------------------------------------------------------------------- #
def load_psychometric(data_dir):
    p = pd.read_csv(os.path.join(data_dir, "psychometric.csv"))
    p.columns = [c.strip() for c in p.columns]
    p = p.rename(columns={"user_id": "user"})
    p["user"] = p["user"].astype(str)
    return p[["user", "O", "C", "E", "A", "N"]].drop_duplicates("user").set_index("user")


def load_ldap(data_dir):
    """Returns (static role table, list of role-change events (user, date))."""
    files = sorted(glob.glob(os.path.join(data_dir, "LDAP", "*.csv")))
    if not files:
        return None, pd.DataFrame(columns=["user", "date"])
    rows = []
    for f in files:
        m = re.search(r"(\d{4})-(\d{2})", os.path.basename(f))
        if not m:
            continue
        d = pd.read_csv(f)
        d.columns = [c.strip().lower() for c in d.columns]
        d["month"] = pd.Timestamp(int(m.group(1)), int(m.group(2)), 1)
        rows.append(d)
    L = pd.concat(rows, ignore_index=True).rename(columns={"user_id": "user"})
    L["user"] = L["user"].astype(str)
    keys = [c for c in ["role", "functional_unit", "department", "team", "supervisor"] if c in L.columns]
    L = L.sort_values(["user", "month"])
    static = L.drop_duplicates("user", keep="first").set_index("user")[[k for k in ["role", "functional_unit", "department"] if k in L.columns]]
    sig = L[keys].astype(str).agg("|".join, axis=1)
    changed = (sig != sig.groupby(L["user"]).shift(1)) & L["user"].eq(L["user"].shift(1))
    events = L.loc[changed, ["user", "month"]].rename(columns={"month": "date"}).reset_index(drop=True)
    return static, events


# --------------------------------------------------------------------------- #
#  Ground truth from the official answer key
# --------------------------------------------------------------------------- #
def load_answers(answers_dir, release):
    """
    Returns
      insiders : DataFrame[user, scenario, start, end]
      events   : DataFrame[user, day, modality, ts]   (event-level malicious activity)
    """
    rel_num = float(release.lower().replace("r", ""))
    ins = pd.read_csv(os.path.join(answers_dir, "insiders.csv"))
    ins.columns = [c.strip().lower() for c in ins.columns]
    ins = ins[pd.to_numeric(ins["dataset"], errors="coerce").round(1) == round(rel_num, 1)].copy()
    if ins.empty:
        raise ValueError(f"No insiders for release {release} in insiders.csv")
    ins["user"] = ins["user"].astype(str)
    ins["start"] = pd.to_datetime(ins["start"], format=DATE_FMT, errors="coerce")
    ins["end"] = pd.to_datetime(ins["end"], format=DATE_FMT, errors="coerce")

    ev = []
    for _, r in ins.iterrows():
        cands = glob.glob(os.path.join(answers_dir, "**", str(r["details"])), recursive=True)
        if cands:
            with open(cands[0], "r", errors="ignore") as fh:
                for line in fh:
                    tok = line.strip().split(",")
                    if len(tok) < 3:
                        continue
                    ts = pd.to_datetime(tok[2], format=DATE_FMT, errors="coerce")
                    if pd.notna(ts):
                        ev.append((r["user"], ts.normalize(), tok[0].strip().lower(), ts))
        else:  # fallback: whole start..end window
            for d in pd.date_range(r["start"].normalize(), r["end"].normalize(), freq="D"):
                ev.append((r["user"], d, "unknown", d))
    events = pd.DataFrame(ev, columns=["user", "day", "modality", "ts"])
    insiders = ins[["user", "scenario", "start", "end"]].drop_duplicates("user").reset_index(drop=True)
    return insiders, events


# --------------------------------------------------------------------------- #
#  Main builder
# --------------------------------------------------------------------------- #
def load_release(data_dir, answers_dir, release="r4.2", use_http=True,
                 http_max_rows=None, cache_dir="./cache", chunksize=2_000_000):
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, f"userday_{release}_http{int(use_http)}.pkl")
    if os.path.exists(cpath):
        print(f"[data] loading cached user-day table {cpath}")
        with open(cpath, "rb") as fh:
            return pickle.load(fh)

    print(f"[data] building user-day table for {release} from {data_dir}")
    tables = []
    for kind, fn in [("logon", agg_logon), ("device", agg_device),
                     ("file", agg_file), ("email", agg_email)]:
        p = os.path.join(data_dir, f"{kind}.csv")
        if os.path.exists(p):
            print(f"  - {kind}.csv")
            tables.append(fn(p, chunksize))
    hp = os.path.join(data_dir, "http.csv")
    if use_http and os.path.exists(hp):
        print("  - http.csv (slow; use --no_http to skip)")
        tables.append(agg_http(hp, chunksize, http_max_rows))
    feats = pd.concat(tables, axis=1)
    feats.index.names = ["user", "day"]

    psych = load_psychometric(data_dir)
    ldap_static, role_events = load_ldap(data_dir)
    insiders, events = load_answers(answers_dir, release)

    users = sorted(set(psych.index) | set(feats.index.get_level_values(0)))
    days = pd.date_range(feats.index.get_level_values(1).min(),
                         feats.index.get_level_values(1).max(), freq="D")
    grid = pd.MultiIndex.from_product([users, days], names=["user", "day"])
    ud = feats.reindex(grid)

    hour_cols = [c for c in ud.columns if c.endswith("_min") or c.endswith("_max")]
    count_cols = [c for c in ud.columns if c not in hour_cols]
    ud[count_cols] = ud[count_cols].fillna(0).astype(np.float32)
    active = ud["logon_n"] > 0 if "logon_n" in ud else ud[count_cols].sum(1) > 0
    # hour features: fill with user's median on active days (neutral value)
    for c in hour_cols:
        med = ud[c].groupby(level=0).transform("median")
        ud[c] = ud[c].fillna(med).fillna(WORK_START if "first" in c else WORK_END).astype(np.float32)
    ud = ud.reset_index()
    ud["active"] = active.values.astype(np.int8)
    ud["weekend"] = (ud["day"].dt.dayofweek >= 5).astype(np.int8)

    # valid span of each user = first..last active day (removes post-termination zeros)
    span = ud[ud["active"] == 1].groupby("user")["day"].agg(["min", "max"])
    ud = ud.merge(span, left_on="user", right_index=True, how="left")
    ud["valid"] = ((ud["day"] >= ud["min"]) & (ud["day"] <= ud["max"])).astype(np.int8)
    ud = ud.drop(columns=["min", "max"])

    # labels
    mal = events.groupby(["user", "day"])["modality"].agg(lambda s: "|".join(sorted(set(s))))
    ud = ud.merge(mal.rename("mal_modalities").reset_index(), on=["user", "day"], how="left")
    ud["mal"] = ud["mal_modalities"].notna().astype(np.int8)
    ud["mal_modalities"] = ud["mal_modalities"].fillna("")

    # role-change flag (LDAP)
    ud["role_change"] = 0
    if len(role_events):
        rc = role_events.assign(role_change=1).rename(columns={"date": "day"})
        ud = ud.drop(columns="role_change").merge(rc, on=["user", "day"], how="left")
        ud["role_change"] = ud["role_change"].fillna(0).astype(np.int8)

    feat_cols = count_cols + hour_cols
    out = dict(ud=ud, feat_cols=feat_cols, count_cols=count_cols, hour_cols=hour_cols,
               psych=psych, ldap=ldap_static, role_events=role_events,
               insiders=insiders, events=events, day0=days[0], release=release)
    with open(cpath, "wb") as fh:
        pickle.dump(out, fh, protocol=4)
    n_ins = ud.loc[ud["mal"] == 1, "user"].nunique()
    print(f"[data] user-days={len(ud):,}  users={len(users)}  features={len(feat_cols)}  "
          f"malicious user-days={int(ud['mal'].sum())}  insiders with events={n_ins}")
    return out


def weekly_table(data):
    """Aggregate user-day -> user-week (sum of counts, mean of hour features)."""
    ud = data["ud"].copy()
    ud["week"] = ((ud["day"] - data["day0"]).dt.days // 7).astype(int)
    ud = ud[ud["valid"] == 1]
    agg = {c: "sum" for c in data["count_cols"]}
    agg.update({c: "mean" for c in data["hour_cols"]})
    agg.update({"mal": "max", "active": "sum", "role_change": "max"})
    wk = ud.groupby(["user", "week"]).agg(agg).reset_index()
    mods = ud[ud["mal"] == 1].groupby(["user", "week"])["mal_modalities"].agg(
        lambda s: "|".join(sorted(set("|".join(s).split("|")) - {""})))
    wk = wk.merge(mods.rename("mal_modalities").reset_index(), on=["user", "week"], how="left")
    wk["mal_modalities"] = wk["mal_modalities"].fillna("")
    return wk.sort_values(["user", "week"]).reset_index(drop=True)
