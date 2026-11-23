def build_windows(wk, T, H, onset_week):
    users, weeks, mal = wk["user"].values, wk["week"].values, wk["mal"].values
    starts, ends, y_det, y_pred, m_pred = [], [], [], [], []
    bounds = np.flatnonzero(np.r_[True, users[1:] != users[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        on = onset_week.get(users[a])
        for e in range(a + 1, b):                      # at least 2 weeks of history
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


def gather(Xb, Xs, W, idx, T):
    """Left-padded windows: xb [n,T,Cb], xs [n,T,Cs] (or None), pad mask [n,T]."""
    n = len(idx)
    xb = np.zeros((n, T, Xb.shape[1]), np.float32)
    xs = np.zeros((n, T, Xs.shape[1]), np.float32) if Xs is not None else None
    pad = np.ones((n, T), np.float32)
    for i, w in enumerate(idx):
        s, e = W["start"][w], W["end"][w]
        L = e - s + 1
        xb[i, T - L:] = Xb[s:e + 1]
        if xs is not None:
            xs[i, T - L:] = Xs[s:e + 1]
        pad[i, T - L:] = 0
    return xb, xs, pad


class DualStreamFiLM(nn.Module):
    """
    C7 - behaviour stream + semantic stream, both FiLM-modulated by personality (OCEAN + peer posterior),
    bidirectional cross-attention, gated fusion, attention pooling, detection + prediction heads.
      fusion='dual'   proposed
      fusion='concat' semantic channels appended to behaviour input (single stream)   [ablation]
      fusion='none'   behaviour only                                                    [ablation]
    """
    def __init__(self, cb, cs, s_in, T, d=64, heads=4, layers=2, drop=0.2, fusion="dual",
                 use_static=True, film=True):
        super().__init__()
        self.fusion, self.use_static, self.film = fusion, use_static, film
        cin = cb + (cs if fusion == "concat" else 0)
        mk_enc = lambda: nn.TransformerEncoder(nn.TransformerEncoderLayer(
            d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu"), layers)
        self.inp_b = nn.Sequential(nn.Linear(cin, d), nn.LayerNorm(d))
        self.enc_b = mk_enc()
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.st = nn.Sequential(nn.Linear(s_in, d), nn.GELU(), nn.Linear(d, d))
        self.film_b = nn.Linear(d, 2 * d)
        if fusion == "dual":
            self.inp_s = nn.Sequential(nn.Linear(cs, d), nn.LayerNorm(d))
            self.enc_s = mk_enc()
            self.film_s = nn.Linear(d, 2 * d)
            self.b2s = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
            self.s2b = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
            self.gate = nn.Linear(2 * d, d)
            self.ln = nn.LayerNorm(d)
        self.pool = nn.Linear(d, 1)
        head = lambda: nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, 1))
        self.h_det, self.h_pred = head(), head()

    def _film(self, h, e, lin):
        if self.use_static and self.film:
            g, b = lin(e).chunk(2, -1)
            h = h * (1 + torch.tanh(g).unsqueeze(1)) + b.unsqueeze(1)
        return h

    def forward(self, xb, xs, s, pad):
        padb = pad.bool()
        if self.fusion == "concat":
            xb = torch.cat([xb, xs], -1)
        e = self.st(s) if self.use_static else torch.zeros(xb.size(0), self.pos.size(-1), device=xb.device)
        hb = self.enc_b(self._film(self.inp_b(xb), e, self.film_b) + self.pos, src_key_padding_mask=padb)
        att, gate = None, None
        if self.fusion == "dual":
            hs = self.enc_s(self._film(self.inp_s(xs), e, self.film_s) + self.pos, src_key_padding_mask=padb)
            cb, att = self.b2s(hb, hs, hs, key_padding_mask=padb)        # behaviour queries semantics
            cs, _ = self.s2b(hs, hb, hb, key_padding_mask=padb)          # semantics queries behaviour
            hb2, hs2 = hb + cb, hs + cs
            gate = torch.sigmoid(self.gate(torch.cat([hb2, hs2], -1)))   # 1 = behaviour, 0 = semantics
            h = self.ln(gate * hb2 + (1 - gate) * hs2)
        else:
            h = hb
        a = torch.softmax(self.pool(h).squeeze(-1).masked_fill(padb, -1e4), -1)
        z = torch.cat([(a.unsqueeze(-1) * h).sum(1), e], -1)
        g_mean = None if gate is None else (gate.mean(-1) * (1 - pad)).sum(1) / (1 - pad).sum(1)
        return self.h_det(z).squeeze(-1), self.h_pred(z).squeeze(-1), g_mean


def focal(logit, y, mask=None, gamma=2.0, alpha=0.75):
    p = torch.sigmoid(logit)
    ce = F.binary_cross_entropy_with_logits(logit, y, reduction="none")
    pt = p * y + (1 - p) * (1 - y)
    l = (alpha * y + (1 - alpha) * (1 - y)) * (1 - pt) ** gamma * ce
    return (l * mask).sum() / mask.sum().clamp(min=1) if mask is not None else l.mean()


def _t(x):
    return None if x is None else torch.from_numpy(x).to(DEV)


@torch.no_grad()
def predict(model, Xb, Xs, S, W, idx, bs=1024):
    model.eval()
    out_d, out_p, out_g = [], [], []
    for i in range(0, len(idx), bs):
        xb, xs, pad = gather(Xb, Xs, W, idx[i:i + bs], WINDOW)
        d, p, g = model(_t(xb), _t(xs), _t(S[idx[i:i + bs]]), _t(pad))
        out_d.append(torch.sigmoid(d).cpu().numpy()); out_p.append(torch.sigmoid(p).cpu().numpy())
        out_g.append(np.full(len(d), np.nan) if g is None else g.cpu().numpy())
    return np.concatenate(out_d), np.concatenate(out_p), np.concatenate(out_g)


def safe_auc(y, s, fn):
    y = np.asarray(y)
    return fn(y, s) if 0 < y.sum() < len(y) else np.nan


def val_score(W, idx, pdet, ppred):
    m = W["m_pred"][idx] == 1
    return np.nanmean([safe_auc(W["y_det"][idx], pdet, average_precision_score),
                       safe_auc(W["y_pred"][idx][m], ppred[m], average_precision_score)])


def train_model(cfg, Xb, Xs, S, W, tr, va, seed):
    set_seed(seed)
    model = DualStreamFiLM(Xb.shape[1], 0 if Xs is None else Xs.shape[1], S.shape[1], WINDOW, D_MODEL,
                           fusion=cfg["fusion"], use_static=cfg.get("static", True),
                           film=cfg.get("film", True)).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    pos = (W["y_det"][tr] + W["y_pred"][tr]) > 0
    w = np.where(pos, 0.15 / max(pos.mean(), 1e-6), 0.85 / max(1 - pos.mean(), 1e-6)); w /= w.sum()
    rng = np.random.default_rng(seed)
    best, state, bad = -np.inf, None, 0
    for ep in range(EPOCHS):
        model.train()
        samp = rng.choice(tr, size=min(SAMPLES_PER_EPOCH, 10 * len(tr)), p=w)
        for i in range(0, len(samp), BATCH):
            b = samp[i:i + BATCH]
            xb, xs, pad = gather(Xb, Xs, W, b, WINDOW)
            xb = _t(xb); xb = xb + 0.05 * torch.randn_like(xb)
            xs = _t(xs)
            if xs is not None:
                xs = xs + 0.05 * torch.randn_like(xs)
            ld, lp, _ = model(xb, xs, _t(S[b]), _t(pad))
            loss = focal(ld, _t(W["y_det"][b])) + focal(lp, _t(W["y_pred"][b]), _t(W["m_pred"][b]))
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sc = val_score(W, va, *predict(model, Xb, Xs, S, W, va)[:2])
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


W = build_windows(wk, WINDOW, HORIZON, onset)
S_full = pd.concat([traits_std, post], axis=1).loc[wk["user"]].values.astype(np.float32)
S_win = S_full[W["end"]]                     # static vector per window
print(f"windows={len(W['end']):,}  detection positives={int(W['y_det'].sum())}  "
      f"prediction positives={int(W['y_pred'].sum())}")
