@torch.no_grad()
def encode_corpus(enc, tag, bs=512, seed=0):
    """
    Embed every kept document, then project to PCA_DIM with a PCA fitted on calibration-period
    documents only (no later information). Stores per document: user, dayn, week, hour, z (float16).
    """
    path = os.path.join(CACHE, f"emb_v2_{RELEASE}_{tag}.pkl")
    if os.path.exists(path):
        print(f"[{tag}] cached embeddings")
        return pickle.load(open(path, "rb"))
    corpus = {}
    use_amp = DEV.type == "cuda"
    for src, cap in TEXT_SOURCES.items():
        U, D, Wk, Hr, E = [], [], [], [], []
        n, t = 0, time.time()
        for ch in read_docs(src, cap, seed=seed):
            txt = ch["content"].values
            out = []
            for i in range(0, len(txt), bs):
                with torch.autocast(device_type=DEV.type, enabled=use_amp):
                    out.append(enc(txt[i:i + bs]).float().cpu().numpy().astype(np.float16))
            E.append(np.concatenate(out)); U.append(ch["user"].values); D.append(ch["dayn"].values)
            Wk.append(ch["week"].values); Hr.append(ch["hour"].values)
            n += len(ch)
            print(f"  [{tag}] {src}: {n:,} docs embedded ({time.time() - t:.0f}s)", end="\r")
        if not E:
            continue
        E = np.concatenate(E); Wk = np.concatenate(Wk)
        cal = Wk < CALIB_WEEKS
        if cal.sum() < 5 * PCA_DIM:
            cal = np.ones(len(E), bool)
        fit_idx = np.flatnonzero(cal)
        fit_idx = np.random.default_rng(seed).choice(fit_idx, min(len(fit_idx), 200_000), replace=False)
        pca = PCA(min(PCA_DIM, E.shape[1]), random_state=seed).fit(E[fit_idx].astype(np.float32))
        Z = np.concatenate([pca.transform(E[i:i + 200_000].astype(np.float32)) for i in range(0, len(E), 200_000)])
        Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
        del E
        corpus[src] = dict(user=np.concatenate(U), dayn=np.concatenate(D), week=Wk,
                           hour=np.concatenate(Hr), z=Z.astype(np.float16))
        print(f"\n  [{tag}] {src}: {n:,} documents, PCA var explained={pca.explained_variance_ratio_.sum():.3f}")
        gc.collect()
    pickle.dump(corpus, open(path, "wb"), protocol=4)
    return corpus


corpora = {"pcda": encode_corpus(encoder, "pcda")}
if RUN_FROZEN_ABLATION and frozen_encoder is not None:
    corpora["frozen"] = encode_corpus(frozen_encoder, "frozen")


def persona_gap(corpus, n_users=200, per_user=20, seed=0):
    """Held-out diagnostic (weeks AFTER calibration): same-user vs different-user cosine."""
    rng = np.random.default_rng(seed)
    src = next(iter(corpus))
    c = corpus[src]
    m = c["week"] >= CALIB_WEEKS
    users = rng.choice(np.unique(c["user"][m]), min(n_users, len(np.unique(c["user"][m]))), replace=False)
    idx = np.concatenate([rng.permutation(np.flatnonzero(m & (c["user"] == u)))[:per_user] for u in users])
    Z = c["z"][idx].astype(np.float32)
    Z /= np.linalg.norm(Z, axis=1, keepdims=True) + 1e-8
    S = Z @ Z.T
    same = c["user"][idx][:, None] == c["user"][idx][None]
    off = ~np.eye(len(S), dtype=bool)
    return float(S[same & off].mean()), float(S[off & ~same].mean())

rows = []
for tag, cp in corpora.items():
    s, d = persona_gap(cp)
    rows.append(dict(encoder=tag, same_user_cos=s, diff_user_cos=d, persona_gap=s - d))
pd.DataFrame(rows).to_csv(f"{OUT}/c5_persona_separability_heldout.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
del encoder, frozen_encoder
gc.collect()
if torch.cuda.is_available():
    torch.cuda.empty_cache()
