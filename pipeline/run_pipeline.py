"""Run the SemDrift-HEW pipeline outside a notebook.

The cells in pipeline/main/ (or pipeline/loso/) are executed in order in one shared
namespace, exactly as they run in the notebooks. Configure with environment variables,
for example:

    RELEASE=r5.2 SEEDS=0,1,2,3,4 WORK=./work TMP=./tmp python pipeline/run_pipeline.py
    RELEASE=r5.2 python pipeline/run_pipeline.py --loso
"""
import glob
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
variant = "loso" if "--loso" in sys.argv else "main"
os.environ.setdefault("WORK", os.path.abspath("./work"))
os.environ.setdefault("TMP", os.path.abspath("./tmp"))
os.makedirs(os.environ["WORK"], exist_ok=True)
os.makedirs(os.environ["TMP"], exist_ok=True)

ns = {"__name__": "__main__"}
for path in sorted(glob.glob(os.path.join(here, variant, "*.py"))):
    print(f"\n===== {os.path.basename(path)} =====", flush=True)
    with open(path) as fh:
        exec(compile(fh.read(), path, "exec"), ns)
