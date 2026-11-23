from transformers import AutoModel, AutoTokenizer

CALIB_WEEKS = max(2, CALIB_DAYS // 7)
DAY0 = data["day0"]


def read_docs(kind, cap, until_day=None, chunksize=200_000, seed=0):
    """
    Yield document chunks [user, day, week, hour, content].
      * per user-day cap uses RANDOM priority (not log order), so after-hours documents are not dropped
      * http: only FIRST VISITS of a domain by that user are kept (novel-domain filter). Repeated
        visits to known sites carry no new semantics, and malicious pages (wikileaks, job boards,
        keylogger sites) are by construction new to the user.
    """
    path = os.path.join(DATA_DIR, f"{kind}.csv")
    if not os.path.exists(path):
        return
    with open(path, "r", errors="ignore") as fh:
        header = fh.readline().strip().lower().split(",")
    cols = [c for c in ["date", "user", "content", "activity", "url"] if c in header]
    if "content" not in cols:
        print(f"  {kind}.csv has no content column, skipped")
        return
    rng = np.random.default_rng(seed)
    seen, dom_seen = {}, {}
    for ch in pd.read_csv(path, usecols=cols, chunksize=chunksize, on_bad_lines="skip", low_memory=False):
        if kind == "email" and "activity" in ch:
            ch = ch[ch["activity"].astype(str).str.lower().eq("send")]
        ch = ch.dropna(subset=["content"])
        ch["date"] = pd.to_datetime(ch["date"], format=DATE_FMT, errors="coerce")
        ch = ch.dropna(subset=["date"])
        ch["day"] = ch["date"].dt.normalize()
        if until_day is not None:
            ch = ch[ch["day"] < until_day]
        ch["user"] = ch["user"].astype(str)
        if kind == "http" and "url" in ch and HTTP_NOVEL_DOMAINS_ONLY:
            dom = ch["url"].astype(str).str.lower().str.extract(r"^(?:https?://)?([^/]+)")[0].fillna("")
            pair = ch["user"] + "|" + dom
            first_in_chunk = ~pair.duplicated()
            new = first_in_chunk & ~pair.map(dom_seen).fillna(False).astype(bool)
            for pr in pair[first_in_chunk].values:
                dom_seen[pr] = True
            ch = ch[new.values]
        # per user-day cap with random priority (counts carried across chunks)
        ch = ch.iloc[rng.permutation(len(ch))]
        k = ch["user"] + "|" + ch["day"].astype(str)
        base = k.map(seen).fillna(0).astype(int)
        ch = ch[(ch.groupby(k).cumcount() + base) < cap]
        if len(ch):
            for kk, v in (ch["user"] + "|" + ch["day"].astype(str)).value_counts().items():
                seen[kk] = seen.get(kk, 0) + v
            ch = ch.sort_values("date")
            ch["week"] = ((ch["day"] - DAY0).dt.days // 7).astype(int)
            ch["dayn"] = (ch["day"] - DAY0).dt.days.astype(int)
            ch["hour"] = ch["date"].dt.hour
            ch["content"] = ch["content"].astype(str).str.slice(0, 2000)
            yield ch[["user", "day", "dayn", "week", "hour", "content"]]
        if until_day is not None and len(ch) == 0:
            break                                   # logs are chronological


class TextEncoder(nn.Module):
    """Transformer sentence encoder with attention-masked mean pooling + L2 normalisation."""
    def __init__(self, name):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModel.from_pretrained(name)

    def forward(self, texts):
        enc = self.tok(list(texts), padding=True, truncation=True, max_length=MAX_TOKENS,
                       return_tensors="pt").to(DEV)
        h = self.lm(**enc).last_hidden_state
        m = enc["attention_mask"].unsqueeze(-1).float()
        return F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1), dim=-1)


def info_nce(a, b, temp=PCDA_TEMP):
    logits = a @ b.t() / temp
    y = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.t(), y))


def pcda_finetune(enc, calib, steps, seed=0):
    """
    C5 - Persona-Contrastive Domain Adaptation (label-free).
      L = InfoNCE(x, x')            SimCSE: two dropout views of the same document
        + lambda * InfoNCE(x, y)    persona: y = another document of the SAME user (calibration period)
    Each batch holds anchors from DISTINCT users, so in-batch negatives are always other people.
    """
    rng = np.random.default_rng(seed)
    grp = {u: v for u, v in calib.groupby("user").indices.items() if len(v) >= 2}
    users = np.array(list(grp))
    B = int(min(PCDA_BATCH, len(users)))
    if B < 4:
        print("  PCDA skipped: not enough users with >=2 documents")
        return enc, []
    texts = calib["content"].values
    opt = torch.optim.AdamW(enc.parameters(), lr=PCDA_LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=PCDA_LR, total_steps=steps, pct_start=0.1)
    use_amp = DEV.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    enc.train()
    log = []
    for step in range(steps):
        us = rng.choice(users, B, replace=False)
        a_idx, p_idx = [], []
        for u in us:
            i, j = rng.choice(grp[u], 2, replace=False)
            a_idx.append(i); p_idx.append(j)
        with torch.autocast(device_type=DEV.type, enabled=use_amp):
            za = enc(texts[a_idx]); za2 = enc(texts[a_idx]); zp = enc(texts[p_idx])
            l_sim, l_per = info_nce(za, za2), info_nce(za, zp)
            loss = l_sim + PCDA_LAMBDA * l_per
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        log.append((step, l_sim.item(), l_per.item()))
        if step % 100 == 0 or step == steps - 1:
            print(f"  PCDA step {step:5d}  simcse={l_sim.item():.3f}  persona={l_per.item():.3f}")
    enc.eval()
    return enc, log


# ---- calibration corpus (first CALIB_DAYS only -> no information from later attacks)
cut = DAY0 + pd.Timedelta(days=CALIB_DAYS)
calib = []
for src, cap in TEXT_SOURCES.items():
    parts = []
    for ch in read_docs(src, cap, until_day=cut):
        parts.append(ch)
        if sum(map(len, parts)) > 80_000:
            break
    if parts:
        c = pd.concat(parts)
        calib.append(c.sample(min(len(c), 60_000), random_state=0).assign(src=src))
calib = pd.concat(calib, ignore_index=True)
print(f"calibration corpus: {len(calib):,} documents from {calib.user.nunique()} users "
      f"({calib.src.value_counts().to_dict()})")
print("example documents:")
for t in calib["content"].sample(3, random_state=1):
    print("   ", t[:160])

pcda_path = os.path.join(CACHE, f"pcda_{RELEASE}_{PCDA_STEPS}.pt")
encoder = TextEncoder(ENCODER_NAME).to(DEV)
if os.path.exists(pcda_path):
    encoder.load_state_dict(torch.load(pcda_path, map_location=DEV)); encoder.eval()
    print("loaded cached PCDA encoder")
else:
    set_seed(0)
    encoder, pcda_log = pcda_finetune(encoder, calib, PCDA_STEPS)
    torch.save(encoder.state_dict(), pcda_path)
    if pcda_log:
        pd.DataFrame(pcda_log, columns=["step", "simcse", "persona"]).to_csv(f"{OUT}/c5_pcda_training_log.csv", index=False)


frozen_encoder = TextEncoder(ENCODER_NAME).to(DEV).eval() if RUN_FROZEN_ABLATION else None
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
