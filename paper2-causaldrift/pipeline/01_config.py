import os

def _env(name, default):
    """Every setting can also be overridden with an environment variable of the same name."""
    v = os.environ.get(name)
    if v is None:
        return default
    if isinstance(default, bool):
        return v.lower() in ("1", "true", "yes")
    return type(default)(v)

# ---------------- data -------------------------------------------------------
RELEASE      = _env("RELEASE", "r5.2")       # r4.2 = development, r5.2 = confirmation
MODE         = _env("MODE", "loso")      # "standard" (5 seeds x 5 user folds) or "loso" (leave-one-scenario-out)
DATA_DIR     = _env("DATA_DIR", "")          # folder with logon.csv ...   ("" = auto-find / download)
ANSWERS_DIR  = _env("ANSWERS_DIR", "")       # folder with insiders.csv    ("" = auto-find / download)
DOWNLOAD_IF_MISSING = _env("DOWNLOAD_IF_MISSING", True)
HF_REPO      = "jinmang2/cert_insider_threat"   # fallback mirror of CERT + answers
WORK         = _env("WORK", "/kaggle/working")
TMP          = _env("TMP", "/kaggle/tmp")
USE_HTTP     = _env("USE_HTTP", True)

# ---------------- C1: drift kinematics ----------------------------------------
BASE_HALFLIFE = _env("BASE_HALFLIFE", 30)    # days; adaptive self-baseline (EWMA mean / variance)
GUARD_DAYS    = _env("GUARD_DAYS", 7)        # most recent days are NOT absorbed into the baseline
GATE_Z        = _env("GATE_Z", 2.5)          # days whose mean |z| exceeds this are not absorbed (drift gating)
ROLE_RESET_DAYS = 14                         # fast re-adaptation after an LDAP role change
ROLE_HALFLIFE = 3                            # half-life used during that period
STATIC_DAYS   = 60                           # baseline length of the "static baseline" ablation
SCALES        = (7, 28)                      # multi-scale smoothing half-lives (days); scale 1 = raw daily z
SIGMA_FLOOR   = 0.1

# ---------------- C2: model ---------------------------------------------------
L_DAYS       = 56                            # input window (8 weeks of days)
HORIZON_DAYS = 28                            # early-warning horizon (4 weeks), same as Paper 1
D_MODEL      = 32                            # per-modality width of the temporal conv network
DILATIONS    = (1, 2, 4, 8, 16)              # receptive field 63 days > L_DAYS
FOLDS        = _env("FOLDS", 5)
SEEDS        = [int(s) for s in _env("SEEDS", "0,1,2" if MODE == "loso" else "0,1,2,3,4").split(",")]   # LOSO: 3 seeds as in Paper 1
EPOCHS       = _env("EPOCHS", 30)
PATIENCE     = _env("PATIENCE", 5)
BATCH        = 256
LR           = 1e-3
SAMPLES_PER_EPOCH = _env("SAMPLES_PER_EPOCH", 20000)
POS_FRAC     = 0.15
VAL_MAX_NEG  = 30000                         # benign validation windows used for early stopping
TARGET_FPR   = 0.01
WINDOW_WK, HORIZON = 8, 4                    # Paper 1 weekly windows (for paired, identical metrics)

RUN_ABLATIONS = _env("RUN_ABLATIONS", True)
ABLATION_SET  = _env("ABLATION_SET", "all" if (RELEASE == "r4.2" and MODE == "standard") else "core")  # "all" or "core"
RUN_BASELINES = _env("RUN_BASELINES", True)
RUN_DEEP_BASELINES = _env("RUN_DEEP_BASELINES", True)
RESUME        = _env("RESUME", True)         # skip (seed, fold) runs already in results_per_fold.csv

# ---------------- C3: attribution ---------------------------------------------
GRANGER_LAG   = 2
GRANGER_ALPHA = 0.05
PRE_DAYS      = 28                           # attribution window starts 28 days before onset
SIG_K         = 6                            # threat prototypes in the drift-signature library

# ---------------- Paper 1 comparison (public results on GitHub) ---------------
P1_URL = ("https://raw.githubusercontent.com/RAMESHDADI/Srujana-Insider-threat-detection/main/results/"
          + ("loso_r5.2/LOSO_results_per_fold.csv" if MODE == "loso" else f"{RELEASE}/results_per_fold.csv"))
P1_FINAL = "SemDrift-HEW hybrid (FINAL MODEL)"

LOSO_SCENARIOS = [int(x) for x in _env("LOSO_SCENARIOS", "").split(",") if x]   # LOSO: run only these held-out scenarios ("" = all)
MERGE_DIRS = [d for d in _env("MERGE_DIRS", "").split(",") if d]   # merge results of several machines
REPORT_ONLY = _env("REPORT_ONLY", False)                         # True = skip training, only build tables/figures

QUICK_RUN    = _env("QUICK_RUN", False)
if QUICK_RUN:
    SEEDS, FOLDS, EPOCHS, PATIENCE, SAMPLES_PER_EPOCH = SEEDS[:1], 3, 4, 2, 4000
    ABLATION_SET = "core"

TAG   = f"{RELEASE}_{MODE}" + ("_quick" if QUICK_RUN else "")
OUT   = f"{WORK}/results_P2_{TAG}"
CACHE = f"{WORK}/cache"
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
print(f"release={RELEASE} mode={MODE} quick={QUICK_RUN} seeds={SEEDS} folds={FOLDS} out={OUT}")
