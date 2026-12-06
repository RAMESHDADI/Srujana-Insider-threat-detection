"""Rebuild every table (tables/) and result figure (figures/) of Paper 2 from results/.

Usage (from anywhere):  python paper2-causaldrift/analysis/run_all.py
The steps are the analysis cells exactly as run for the paper, executed in order in one namespace.
Paper 1 (SemDrift-HEW) per-run results are read from the repository's top-level results/ folder.
"""
import os
import pathlib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
os.chdir(ROOT)
os.makedirs("tables", exist_ok=True)
os.makedirs("figures", exist_ok=True)

# The paper's figures were styled with a plotting helper that is not part of this repository.
# These stand-ins keep the same figures, without the automatic layout checks.
ns = {"__file__": str(HERE / "run_all.py"), "plt": plt, "np": np,
      "apply_figure_style": lambda **k: plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                                                           "axes.spines.right": False, "legend.frameon": False}),
      "render_check": lambda *a, **k: {}}


def load(step):
    s = (HERE / f"step{step}.py").read_text(encoding="utf-8")
    s = s.replace("'p2/fig", "'figures").replace("f'p2/fig", "f'figures").replace("'p2/", "'tables/").replace("f'p2/", "f'tables/")
    s = s.replace("os.makedirs('p2',exist_ok=True)", "").replace("os.makedirs('p2/fig',exist_ok=True)", "")
    # the figure cells start by loading the plotting helper; skip that part
    lines = [l for l in s.splitlines() if "_helper_files" not in l and "_plugins" not in l]
    out, skip = [], False
    for l in lines:
        if l.startswith("try:") or l.startswith("except OSError"):
            skip = True
            continue
        if skip and (l.startswith("    ") or not l.strip()):
            continue
        skip = False
        out.append(l)
    return "\n".join(out)


for step in range(1, 9):
    try:
        exec(compile(load(step), f"step{step}.py", "exec"), ns)
        print(f"step {step}: ok")
    except Exception as e:  # step 5 also computes optional extras that need every LOSO file
        print(f"step {step}: {type(e).__name__}: {e}")
