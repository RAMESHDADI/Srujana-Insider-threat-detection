import subprocess, sys, importlib.util
for pkg in ["huggingface_hub"]:
    if importlib.util.find_spec(pkg) is None:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)

import gc, glob, json, math, pickle, re, tarfile, time, warnings, zipfile, itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
import torch, torch.nn as nn, torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()

def set_seed(s):
    np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

def safe_auc(y, s, fn):
    y = np.asarray(y)
    return fn(y, s) if 0 < y.sum() < len(y) else np.nan

rk = lambda x, ref: np.searchsorted(np.sort(ref), x) / max(len(ref), 1)   # rank against a reference distribution
print("device:", DEV, "| torch", torch.__version__)
