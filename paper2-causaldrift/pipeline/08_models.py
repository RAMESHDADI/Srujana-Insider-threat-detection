def focal(logit, y, mask=None, gamma=2.0, alpha=0.75):       # Paper 1
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    l = (alpha * y + (1 - alpha) * (1 - y)) * (1 - pt) ** gamma * ce
    return (l * mask).sum() / mask.sum().clamp(min=1) if mask is not None else l.mean()


class TCNBlock(nn.Module):
    def __init__(self, d, dil, k=3, drop=0.1):
        super().__init__()
        self.pad = (k - 1) * dil
        self.c1 = nn.Conv1d(d, d, k, dilation=dil)
        self.c2 = nn.Conv1d(d, d, k, dilation=dil)
        self.drop = nn.Dropout(drop)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):                                   # x [N, d, L]
        h = self.drop(F.gelu(self.c1(F.pad(x, (self.pad, 0)))))
        h = self.drop(self.c2(F.pad(h, (self.pad, 0))))
        return self.norm((x + h).transpose(1, 2)).transpose(1, 2)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w = nn.Linear(d, 1)

    def forward(self, h, pad):                              # h [B, L, d], pad [B, L]
        s = self.w(h).squeeze(-1).masked_fill(pad > 0, -1e4)
        a = torch.softmax(s, 1)
        return (a.unsqueeze(-1) * h).sum(1)


def heads(din):
    mk = lambda: nn.Sequential(nn.Linear(din, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 1))
    return mk(), mk()


class CausalDriftNet(nn.Module):
    """Per-modality multi-scale TCN + cross-modal attention + modality/temporal pooling (C2)."""
    def __init__(self, groups, d=D_MODEL, cross=True):
        super().__init__()
        self.groups = [torch.as_tensor(g, dtype=torch.long) for g in groups]
        self.cross = cross
        self.proj = nn.ModuleList([nn.Linear(len(g), d) for g in groups])
        self.memb = nn.Parameter(torch.randn(len(groups), d) * 0.02)
        self.tcn = nn.Sequential(*[TCNBlock(d, k) for k in DILATIONS])
        if cross:
            self.xatt = nn.MultiheadAttention(d, 4, dropout=0.1, batch_first=True)
            self.xnorm = nn.LayerNorm(d)
        self.q = nn.Linear(d, 1)
        self.tpool = AttnPool(d)
        self.det, self.pred = heads(2 * d)

    def forward(self, x, pad):
        B, L, _ = x.shape
        G = len(self.groups)
        h = torch.stack([p(x[..., g.to(x.device)]) + self.memb[i] for i, (p, g) in enumerate(zip(self.proj, self.groups))], 1)
        h = self.tcn(h.reshape(B * G, L, -1).transpose(1, 2)).transpose(1, 2).reshape(B, G, L, -1)
        h = h.permute(0, 2, 1, 3).reshape(B * L, G, -1)               # tokens = modalities at each day
        if self.cross:
            a, _ = self.xatt(h, h, h)
            h = self.xnorm(h + a)
        beta = torch.softmax(self.q(h).squeeze(-1), -1)                # modality weights [B*L, G]
        hm = (beta.unsqueeze(-1) * h).sum(1).reshape(B, L, -1)
        z = torch.cat([self.tpool(hm, pad), hm[:, -1]], 1)
        return self.det(z).squeeze(-1), self.pred(z).squeeze(-1), z, beta.reshape(B, L, G)[:, -1]


class RecurrentClf(nn.Module):
    """GRU ablation (kind='gru'), LSTM baseline (kind='lstm'), CNN-LSTM baseline (kind='cnnlstm')."""
    def __init__(self, c, kind="lstm", d=64):
        super().__init__()
        self.kind = kind
        if kind == "cnnlstm":
            self.cnn = nn.Sequential(nn.Conv1d(c, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, d, 3, padding=1), nn.ReLU())
            c = d
        rnn = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn(c, d, num_layers=2 if kind != "cnnlstm" else 1, batch_first=True, dropout=0.2 if kind != "cnnlstm" else 0)
        self.det, self.pred = heads(d)

    def forward(self, x, pad):
        if self.kind == "cnnlstm":
            x = self.cnn(x.transpose(1, 2)).transpose(1, 2)
        o, _ = self.rnn(x)
        z = o[:, -1]
        return self.det(z).squeeze(-1), self.pred(z).squeeze(-1), z, None


class TransformerClf(nn.Module):
    def __init__(self, c, d=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(c, d), nn.LayerNorm(d))
        self.pos = nn.Parameter(torch.randn(1, L_DAYS, d) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, 0.2, batch_first=True, norm_first=True), 2)
        self.pool = AttnPool(d)
        self.det, self.pred = heads(d)

    def forward(self, x, pad):
        h = self.enc(self.inp(x) + self.pos, src_key_padding_mask=pad > 0)
        z = self.pool(h, pad)
        return self.det(z).squeeze(-1), self.pred(z).squeeze(-1), z, None


class LSTMAE(nn.Module):
    def __init__(self, c, d=64):
        super().__init__()
        self.enc = nn.LSTM(c, d, batch_first=True)
        self.dec = nn.LSTM(d, d, batch_first=True)
        self.out = nn.Linear(d, c)

    def forward(self, x, pad):
        _, (h, _) = self.enc(x)
        o, _ = self.dec(h[-1].unsqueeze(1).repeat(1, x.shape[1], 1))
        return self.out(o)


T_ = lambda a: torch.from_numpy(a).to(DEV)


def _val_rows(va, seed):
    pos = va[(y_det_d[va] + y_pred_d[va]) > 0]
    neg = va[(y_det_d[va] + y_pred_d[va]) == 0]
    neg = np.random.default_rng(seed).choice(neg, min(len(neg), VAL_MAX_NEG), replace=False)
    return np.sort(np.r_[pos, neg])


def _daily_val_score(rows, sd, sp):
    m = m_pred_d[rows] == 1
    return np.nanmean([safe_auc(y_det_d[rows], sd, average_precision_score),
                       safe_auc(y_pred_d[rows][m], sp[m], average_precision_score)])


@torch.no_grad()
def predict(model, X, rows, bs=2048, emb=False):
    model.eval()
    D, P, Z, Bt = [], [], [], []
    for i in range(0, len(rows), bs):
        x, pad = gather_d(X, rows[i:i + bs])
        d, p, z, b = model(T_(x), T_(pad))
        D.append(torch.sigmoid(d).cpu().numpy()); P.append(torch.sigmoid(p).cpu().numpy())
        if emb:
            Z.append(z.cpu().numpy()); Bt.append(b.cpu().numpy() if b is not None else np.zeros((len(d), 1)))
    out = (np.concatenate(D), np.concatenate(P))
    return out + ((np.concatenate(Z), np.concatenate(Bt)) if emb else ())


def train_sup(make, X, tr, va, seed, tag=""):
    set_seed(seed)
    model = make().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    pos = (y_det_d[tr] + y_pred_d[tr]) > 0
    w = np.where(pos, POS_FRAC / max(pos.mean(), 1e-6), (1 - POS_FRAC) / max(1 - pos.mean(), 1e-6)); w /= w.sum()
    rng = np.random.default_rng(seed)
    vr = _val_rows(va, seed)
    best, state, bad = -np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        samp = rng.choice(tr, size=min(SAMPLES_PER_EPOCH, 10 * len(tr)), p=w)
        for i in range(0, len(samp), BATCH):
            b = samp[i:i + BATCH]
            x, pad = gather_d(X, b)
            x = T_(x); x = x + 0.05 * torch.randn_like(x)
            ld, lp, _, _ = model(x, T_(pad))
            loss = focal(ld, T_(y_det_d[b])) + focal(lp, T_(y_pred_d[b]), T_(m_pred_d[b]))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sc = _daily_val_score(vr, *predict(model, X, vr))
        sc = -loss.item() if np.isnan(sc) else sc
        if sc > best:
            best, bad = sc, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    model.load_state_dict(state)
    return model


def train_ae(X, tr, seed):
    set_seed(seed)
    model = LSTMAE(X.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    ben = tr[~is_ins_d[tr]]
    rng = np.random.default_rng(seed)
    for ep in range(max(3, EPOCHS // 3)):
        model.train()
        for i in range(0, min(SAMPLES_PER_EPOCH, len(ben)), BATCH):
            b = rng.choice(ben, BATCH)
            x, pad = gather_d(X, b)
            x, keep = T_(x), 1 - T_(pad)
            loss = (((model(x, None) - x) ** 2).mean(-1) * keep).sum() / keep.sum()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


@torch.no_grad()
def ae_score(model, X, rows, bs=2048):
    model.eval()
    out = []
    for i in range(0, len(rows), bs):
        x, pad = gather_d(X, rows[i:i + bs])
        x = T_(x)
        e = ((model(x, None) - x) ** 2).mean(-1)[:, -7:]
        out.append(e.mean(1).cpu().numpy())
    return np.concatenate(out)


_SUMMARY_CACHE = {}


def summary(X, rows, bs=4000):
    """Window summary for tree / forest models: last day, mean of last 7 days, max of last 28 days."""
    key = (id(X), X.shape[1], len(rows), int(rows[:50].sum()), int(rows[-50:].sum()))
    if key in _SUMMARY_CACHE:
        return _SUMMARY_CACHE[key]
    out = []
    for i in range(0, len(rows), bs):
        x, pad = gather_d(X, rows[i:i + bs])
        out.append(np.concatenate([x[:, -1], x[:, -7:].mean(1), x[:, -28:].max(1)], 1))
    res = np.concatenate(out).astype(np.float32)
    if len(_SUMMARY_CACHE) > 8:
        _SUMMARY_CACHE.clear()
    _SUMMARY_CACHE[key] = res
    return res


def train_gbdt(X, tr, va, te, seed):
    rng = np.random.default_rng(seed)
    out = []
    for y, msk in [(y_det_d, None), (y_pred_d, m_pred_d)]:
        cand = tr if msk is None else tr[msk[tr] == 1]
        pos, neg = cand[y[cand] == 1], cand[y[cand] == 0]
        if len(pos) < 2:
            out += [np.zeros(len(va)), np.zeros(len(te))]; continue
        fit = np.r_[pos, rng.choice(neg, min(len(neg), 40000), replace=False)]
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced",
                                             random_state=seed).fit(summary(X, fit), y[fit])
        out += [clf.predict_proba(summary(X, va))[:, 1], clf.predict_proba(summary(X, te))[:, 1]]
    return out[0], out[2], out[1], out[3]          # det_va, pred_va, det_te, pred_te


def train_iforest(X, tr, va, te, seed):
    ben = tr[~is_ins_d[tr]]
    sub = np.random.default_rng(seed).choice(ben, min(len(ben), 40000), replace=False)
    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1).fit(summary(X, sub))
    sv, st = -iso.score_samples(summary(X, va)), -iso.score_samples(summary(X, te))
    return rk(sv, sv), rk(sv, sv), rk(st, sv), rk(st, sv)


def groups_for(names_mod, keep_types=None, types=None):
    """Channel groups per modality (+ context) for CausalDriftNet; optionally restrict kinematic types."""
    sel = np.ones(len(names_mod), bool) if keep_types is None else np.isin(types, list(keep_types) + ["D", "ctx"])
    gs = [(m, np.flatnonzero(sel & (names_mod == m))) for m in MODS + ["ctx"]]
    gs = [(m, g) for m, g in gs if len(g)]
    return [g for _, g in gs], [m for m, _ in gs]
