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
RELEASE      = _env("RELEASE", "r5.2")       # LOSO needs >= 2 insiders per scenario: r5.2 (4 scenarios) or r4.2 (3)
DATA_DIR     = _env("DATA_DIR", "")          # folder with logon.csv ...   ("" = auto-find / download)
ANSWERS_DIR  = _env("ANSWERS_DIR", "")       # folder with insiders.csv    ("" = auto-find / download)
DOWNLOAD_IF_MISSING = _env("DOWNLOAD_IF_MISSING", True)
HF_REPO      = "jinmang2/cert_insider_threat"   # Hugging Face mirror of CERT + answers
WORK         = _env("WORK", "/kaggle/working")
TMP          = _env("TMP", "/kaggle/tmp")       # large scratch disk for the raw data
USE_HTTP     = _env("USE_HTTP", True)

# ---------------- text / semantics (C5, C6) ---------------------------------
ENCODER_NAME = _env("ENCODER_NAME", "sentence-transformers/all-MiniLM-L6-v2")
TEXT_SOURCES = {"email": 30, "file": 30, "http": 15}  # source -> max documents per user-day
HTTP_NOVEL_DOMAINS_ONLY = True                    # web: embed first visits of a domain only
MAX_TOKENS   = _env("MAX_TOKENS", 128)
CALIB_DAYS   = _env("CALIB_DAYS", 90)        # unsupervised calibration period (encoder/PCA/prototypes)
PCDA_STEPS   = _env("PCDA_STEPS", 2500)
PCDA_BATCH   = _env("PCDA_BATCH", 64)
PCDA_LR      = _env("PCDA_LR", 5e-5)
PCDA_LAMBDA  = _env("PCDA_LAMBDA", 1.0)      # weight of the persona-contrastive term
PCDA_TEMP    = 0.05
DOCS_PER_WEEK = 32                           # document cloud size per user-week
HIST_DOCS    = 64                            # cloud size for history / peer references
BANK_DOCS    = 256                           # k-NN novelty memory bank
PCA_DIM      = 64
N_PROTO      = 32                            # semantic prototypes (topics) per source
RUN_FROZEN_ABLATION = _env("RUN_FROZEN_ABLATION", True)    # needed: the FINAL model uses the general-purpose (frozen) encoder   # also embed with the un-adapted encoder
NOVELTY_Q    = 0.95                          # C6a: exceedance level for extreme-value (EVT) tail model
REF_BANK     = 20000                         # C6a: organisation reference bank (calibration docs)

# ---------------- model / protocol ------------------------------------------
WINDOW, HORIZON = 8, 4                       # weeks of history, prediction horizon (weeks)
FOLDS        = _env("FOLDS", 5)
SEEDS        = [int(s) for s in _env("SEEDS", "0,1,2").split(",")]   # per held-out scenario: 3 seeds x 5 benign folds = 15 runs
EPOCHS       = _env("EPOCHS", 40)
PATIENCE     = 6
BATCH        = 256
LR           = 1e-3
D_MODEL      = 64
SAMPLES_PER_EPOCH = _env("SAMPLES_PER_EPOCH", 30000)
TARGET_FPR   = 0.01
RUN_ABLATIONS = _env("RUN_ABLATIONS", True)
ABLATION_SET = _env("ABLATION_SET", "core")    # "all" (12 ablations) or "core" (7 key ones, ~40% less time)
RUN_BASELINES = _env("RUN_BASELINES", True)
MISSING_RATES = []
MAX_K        = _env("MAX_K", 12)

QUICK_RUN    = _env("QUICK_RUN", False)      # True = 1 seed, 3 folds, no ablations (first sanity run)
if QUICK_RUN:
    SEEDS, FOLDS, EPOCHS, RUN_ABLATIONS, MISSING_RATES = SEEDS[:1], 3, min(EPOCHS, 15), False, []
    PCDA_STEPS, RUN_FROZEN_ABLATION = min(PCDA_STEPS, 800), False

OUT   = f"{WORK}/results_LOSO_{RELEASE}" + ("_quick" if QUICK_RUN else "")
CACHE = f"{WORK}/cache"
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
print(f"release={RELEASE}  quick={QUICK_RUN}  seeds={SEEDS}  folds={FOLDS}  out={OUT}")
