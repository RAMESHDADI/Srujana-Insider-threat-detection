KIN_TYPES = ["z", "zc", "S7", "S28", "V7", "V28", "A7"]


def _to3d(X, fill=0.0):
    """Long user-day rows -> padded [users, days, F] array (rows of a user are contiguous days)."""
    uid = np.searchsorted(_b, np.arange(len(X)), side="right") - 1
    tix = np.arange(len(X)) - row_start
    nU, nT = len(_b), int(tix.max()) + 1
    A = np.full((nU, nT) + X.shape[1:], fill, np.float32)
    A[uid, tix] = X
    return A, uid, tix


def _ewm_series(Z3, valid3, halflife):
    a = 1 - 0.5 ** (1.0 / halflife)
    S = np.zeros_like(Z3); s = np.zeros(Z3.shape[::2], np.float32)
    for t in range(Z3.shape[1]):
        m = valid3[:, t][:, None]
        s = np.where(m, (1 - a) * s + a * Z3[:, t], s)
        S[:, t] = s
    return S


def _lagdiff(S3, k):
    D = np.zeros_like(S3)
    D[:, k:] = S3[:, k:] - S3[:, :-k]
    D[:, :k] = S3[:, :k] - S3[:, :1]
    return D


def kinematics(variant="full"):
    path = os.path.join(CACHE, f"P2_kin_{RELEASE}_{variant}.npy")
    if os.path.exists(path):
        return np.load(path, mmap_mode=None)
    t0 = time.time()
    X3, uid, tix = _to3d(Xraw)
    valid3, _, _ = _to3d(np.ones(len(Xraw), np.float32))
    valid3 = valid3 > 0
    rc3, _, _ = _to3d(role_change_d.astype(np.float32))
    nU, nT, nF = X3.shape
    a0 = 1 - 0.5 ** (1.0 / BASE_HALFLIFE)
    a_fast = 1 - 0.5 ** (1.0 / ROLE_HALFLIFE)
    mu = np.repeat(np.median(X3[:, 0], 0, keepdims=True), nU, 0)          # causal init: population, day 0
    var = np.repeat(X3[:, 0].var(0, keepdims=True) + 0.25, nU, 0)
    Z3 = np.zeros_like(X3); G = np.zeros((nU, nT), np.float32)
    since_role = np.full(nU, 10 ** 6)
    for t in range(nT):
        z = (X3[:, t] - mu) / (np.sqrt(var) + SIGMA_FLOOR)
        z = np.clip(z, -10, 10) * valid3[:, t][:, None]
        Z3[:, t] = z
        G[:, t] = np.abs(z).mean(1)
        c = t - GUARD_DAYS
        if c < 0:
            continue
        since_role = np.where(rc3[:, c] > 0, 0, since_role + 1)
        if variant == "static":
            a = np.full(nU, a0 if c < STATIC_DAYS else 0.0)
        elif variant == "plain":
            a = np.full(nU, a0)
        else:
            a = np.where(G[:, c] < GATE_Z, a0, 0.0)
            a = np.where(since_role < ROLE_RESET_DAYS, a_fast, a)
        a = (a * valid3[:, c])[:, None].astype(np.float32)
        d = X3[:, c] - mu
        mu = mu + a * d
        var = (1 - a) * (var + a * d * d)
    z_long = Z3[uid, tix]
    if variant == "plain":
        zc_long = z_long
    else:                                                     # department correction (same calendar day)
        med = pd.DataFrame(z_long).groupby([dd["dayn"].values, dept_d]).transform("median").values
        zc_long = np.clip(z_long - med, -10, 10).astype(np.float32)
    ZC3, _, _ = _to3d(zc_long)
    S7, S28 = _ewm_series(ZC3, valid3, SCALES[0]), _ewm_series(ZC3, valid3, SCALES[1])
    V7, V28 = _lagdiff(S7, SCALES[0]), _lagdiff(S28, SCALES[1])
    A7 = _lagdiff(V7, SCALES[0])
    blocks = [z_long, zc_long] + [B[uid, tix] for B in (S7, S28, V7, V28, A7)]
    Dm = np.stack([np.abs(zc_long[:, [i for i, f in enumerate(FEATS) if MOD_OF[f] == m]]).max(1) for m in MODS], 1)
    ctx = np.stack([dd["active"].values, dd["weekend"].values, (tix < GUARD_DAYS + 14)], 1).astype(np.float32)
    K = np.clip(np.concatenate(blocks + [Dm, ctx], 1), -10, 10).astype(np.float32)
    np.save(path, K)
    print(f"[C1] kinematics '{variant}': {K.shape} in {time.time() - t0:.0f}s")
    return K


KIN_NAMES = [f"{k}|{f}" for k in KIN_TYPES for f in FEATS] + [f"D|{m}" for m in MODS] + ["ctx|active", "ctx|weekend", "ctx|burnin"]
KIN_MOD = np.array([MOD_OF[n.split("|")[1]] if n.split("|")[0] in KIN_TYPES else (n.split("|")[1] if n.startswith("D|") else "ctx")
                    for n in KIN_NAMES])
KIN_TYPE = np.array([n.split("|")[0] for n in KIN_NAMES])
KIN = {"full": kinematics("full")}
if RUN_ABLATIONS:
    KIN["static"] = kinematics("static")
    KIN["plain"] = kinematics("plain")
D_IDX = np.array([KIN_NAMES.index(f"D|{m}") for m in MODS])
DRIFT_D = KIN["full"][:, D_IDX]                            # [rows, modalities]: modality drift series

# raw daily features for the baselines (global, label-free standardisation)
_R = np.concatenate([Xraw, dd[["active", "weekend"]].values.astype(np.float32)], 1)
RAW = ((_R - _R.mean(0)) / (_R.std(0) + 1e-6)).clip(-10, 10).astype(np.float32)
RAW_MOD = np.array([MOD_OF[f] for f in FEATS] + ["ctx", "ctx"])
print(f"kinematic channels={len(KIN_NAMES)} | raw channels={RAW.shape[1]}")
