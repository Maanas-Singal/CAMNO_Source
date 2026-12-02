"""
Publication figures for the CAMNO study (vector PDF + PNG preview)
==================================================================

Generates all figures of the manuscript from the result files produced by
``benchmark.py`` and ``analysis.py``.

Figures
-------
fig_convergence   mean best-so-far fitness versus the fraction of NFE used
fig_boxplots      distribution of the final fitness over independent runs
fig_tradeoff      makespan versus SLA-violation trade-off
fig_scalability   wall-clock time versus problem size
fig_friedman      Friedman mean ranks
fig_improvement   relative fitness improvement of CAMNO over each competitor
fig_ablation      effect of removing individual CAMNO components
fig_operators     adaptive operator-selection probabilities (single runs)

Colour policy: the figures contrast CAMNO with all other methods, therefore
CAMNO is drawn in blue and the original MNO in orange, whereas the eight
2023-2025 baselines are context and share one neutral grey; they are
identified by axis labels or direct labels (never by colour alone).

Input and output directories are taken from the environment variables
``CAMNO_RESULTS_DIR`` and ``CAMNO_FIGURES_DIR`` (see "Directory configuration"
below).  The option ``--no-ops`` skips ``fig_operators``, which requires
re-running CAMNO.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------------------
# Directory configuration
# ---------------------------------------------------------------------------
# No machine-specific location is hard-coded.  Directories are read from the
# environment variables CAMNO_RESULTS_DIR and CAMNO_FIGURES_DIR; if unset,
# "results" and "figures" sub-directories next to this script are used.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)                 # make the sibling modules importable
RES = os.environ.get("CAMNO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))
FIG = os.environ.get("CAMNO_FIGURES_DIR", os.path.join(SCRIPT_DIR, "figures"))
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------------------
# Study constants
# ---------------------------------------------------------------------------
WLS = ["small", "medium", "large", "xlarge"]
WL_TITLE = {"small": "Small (50 tasks, 10 VMs)", "medium": "Medium (200 tasks, 20 VMs)",
            "large": "Large (500 tasks, 40 VMs)", "xlarge": "X-large (1000 tasks, 60 VMs)"}
NFE = {"small": 10_000, "medium": 20_000, "large": 30_000, "xlarge": 40_000}   # evaluation budgets
NTASK = {"small": 50, "medium": 200, "large": 500, "xlarge": 1000}
WL_SHORT = {"small": "Small", "medium": "Medium", "large": "Large", "xlarge": "X-large"}
ALGS = ["CAMNO", "MNO", "RIME", "COA", "HO", "SBOA", "EEFO", "APO", "SFOA", "MSO"]
BASELINES = ALGS[2:]

# ---- colour palette (light mode) -----------------------------------------
SURFACE = "#fcfcfb"                                  # figure / axes background
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"   # primary, secondary and muted text
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"                  # CAMNO, MNO
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # categorical
CONTEXT = "#b4b2aa"           # baseline grey (context series)
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
       "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]               # sequential (blue)


def colour(a):
    """Return the colour associated with algorithm ``a``."""
    return BLUE if a == "CAMNO" else (ORANGE if a == "MNO" else CONTEXT)


# Global Matplotlib style shared by all figures.
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlecolor": INK, "axes.titleweight": "regular", "lines.solid_capstyle": "round",
    "savefig.bbox": "tight", "savefig.dpi": 300, "pdf.fonttype": 42,
})


def save(fig, name):
    """Save ``fig`` as vector PDF and PNG preview in ``<FIGURES_DIR>`` and close it."""
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=170)
    plt.close(fig)
    print("  saved", name)


def load_traces():
    """Load the convergence traces of the main suite.

    Returns
    -------
    dict
        ``(workload, algorithm) -> array of shape (n_runs, n_checkpoints)``.
    """
    out = {}
    with open(os.path.join(RES, "main_traces.jsonl")) as fh:
        for line in fh:
            d = json.loads(line)
            out.setdefault((d["workload"], d["algorithm"]), []).append(d["trace"])
    return {k: np.array(v) for k, v in out.items()}


# ------------------------------------------------------------------ figures
def fig_convergence(df, heur):
    """Convergence curves (mean of the independent runs) for the four workloads."""
    tr = load_traces()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, w in zip(axes.ravel(), WLS):
        finals = {}
        x = np.linspace(1, 100, 100)                    # percentage of the NFE budget
        for a in BASELINES + ["MNO", "CAMNO"]:          # CAMNO drawn last (on top)
            if (w, a) not in tr:
                continue
            m = tr[(w, a)].mean(axis=0)
            finals[a] = m[-1]
            lw = 2.0 if a in ("CAMNO", "MNO") else 1.0
            ax.plot(x, m, color=colour(a), lw=lw, zorder=3 if a == "CAMNO" else 2)
        # Reference line: fitness of the MCT list heuristic
        mct = heur[(heur.workload == w) & (heur.algorithm == "MCT")].fitness.iloc[0]
        ax.axhline(mct, color=INK2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.text(1.5, mct, " MCT heuristic", va="bottom", ha="left", fontsize=7, color=INK2)
        lo = min(finals.values()) * 0.93
        hi = max(finals.values()) * 1.12
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, 100)
        # direct labels: CAMNO, MNO, best baseline
        bb = min(BASELINES, key=lambda a: finals.get(a, np.inf))
        for a, txt in [("CAMNO", "CAMNO"), ("MNO", "MNO"), (bb, f"best baseline ({bb})")]:
            ax.annotate(txt, xy=(100, finals[a]), xytext=(-4, 4 if a != "MNO" else -10),
                        textcoords="offset points", ha="right", fontsize=7, color=INK)
        ax.set_title(WL_TITLE[w], loc="left")
        ax.set_xlabel(f"Evaluations used (% of {NFE[w]:,})")
        ax.set_ylabel("Best fitness (mean of 30 runs)")
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=2),
         plt.Line2D([], [], color=CONTEXT, lw=1), plt.Line2D([], [], color=INK2, lw=0.9, ls=(0, (4, 3)))]
    fig.legend(h, ["CAMNO (proposed)", "MNO (original)", "2023–2025 baselines (8)", "MCT list heuristic"],
               loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig_convergence")


def fig_boxplots(df):
    """Box plots of the final fitness per workload, algorithms ordered by median fitness."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.9))
    for ax, w in zip(axes, WLS):
        d = df[df.workload == w]
        order = sorted(ALGS, key=lambda a: d[d.algorithm == a].fitness.median())
        data = [d[d.algorithm == a].fitness.values for a in order]
        bp = ax.boxplot(data, orientation="vertical", patch_artist=True, widths=0.6, showfliers=True,
                        medianprops=dict(color=INK, lw=1.0), whiskerprops=dict(color=MUTED, lw=0.8),
                        capprops=dict(color=MUTED, lw=0.8),
                        flierprops=dict(marker="o", ms=2.5, mfc=MUTED, mec="none"))
        for patch, a in zip(bp["boxes"], order):
            patch.set_facecolor(colour(a)); patch.set_edgecolor(SURFACE); patch.set_linewidth(1.0)
        for pos, a in enumerate(order, 1):          # coloured median marker keeps identity visible
            if a in ("CAMNO", "MNO"):
                ax.plot(pos, np.median(data[pos - 1]), marker="o", ms=5, color=colour(a),
                        mec=SURFACE, mew=1.2, zorder=4)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(order, rotation=90, fontsize=7)
        ax.set_title(WL_SHORT[w], loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Best fitness per run")
    fig.tight_layout()
    save(fig, "fig_boxplots")


def fig_tradeoff(df):
    """Scatter plot of mean makespan versus mean SLA-violation rate for every algorithm."""
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6))
    for ax, w in zip(axes, WLS):
        d = df[df.workload == w].groupby("algorithm")[["makespan", "sla_violation_rate"]].mean()
        for a in BASELINES + ["MNO", "CAMNO"]:
            mk, sv = d.loc[a, "makespan"], 100 * d.loc[a, "sla_violation_rate"]
            ax.scatter(mk, sv, s=36 if a in ("CAMNO", "MNO") else 22, color=colour(a),
                       edgecolor=SURFACE, linewidth=1.5, zorder=3)
            if a in ("CAMNO", "MNO"):
                ax.annotate(a, (mk, sv), xytext=(5, -3), textcoords="offset points", fontsize=7, color=INK)
        ax.set_title(WL_SHORT[w], loc="left")
        ax.set_xlabel("Makespan (s)")
        ax.margins(0.15)
    axes[0].set_ylabel("SLA violation (%)")
    h = [plt.Line2D([], [], marker="o", ls="", color=c, ms=6) for c in (BLUE, ORANGE, CONTEXT)]
    fig.legend(h, ["CAMNO", "MNO", "2023–2025 baselines"], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, "fig_tradeoff")


def fig_friedman():
    """Horizontal bar chart of the Friedman mean ranks (read from ``friedman_ranks.csv``)."""
    r = pd.read_csv(os.path.join(RES, "friedman_ranks.csv"), index_col=0)["mean_rank"].sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    y = np.arange(len(r))
    ax.barh(y, r.values, height=0.55, color=[colour(a) for a in r.index], edgecolor=SURFACE, linewidth=1)
    for yi, v in zip(y, r.values):
        ax.text(v + 0.08, yi, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y); ax.set_yticklabels(r.index)
    ax.set_xlabel("Friedman mean rank (lower is better)")
    ax.set_xlim(0, r.max() * 1.15)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig_friedman")


def fig_improvement_heatmap():
    """Heat map of CAMNO's relative fitness improvement (read from ``stats_main.csv``)."""
    st = pd.read_csv(os.path.join(RES, "stats_main.csv"))
    st = st[st.metric == "fitness"]
    comps = ALGS[1:]
    M = np.array([[st[(st.workload == w) & (st.competitor == a)].improvement_pct.iloc[0] for w in WLS]
                  for a in comps])
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ[:11])
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    im = ax.imshow(M, cmap=cmap, aspect="auto", vmin=0, vmax=max(1, M.max()))
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            rgba = cmap((v - 0) / max(1, M.max()))
            lum = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]     # relative luminance
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7,
                    color="white" if lum < 0.5 else INK)                     # keep the labels legible
    ax.set_xticks(range(len(WLS))); ax.set_xticklabels([WL_SHORT[w] for w in WLS])
    ax.set_yticks(range(len(comps))); ax.set_yticklabels(comps)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    # white separators between cells (surface gap)
    ax.set_xticks(np.arange(-.5, len(WLS), 1), minor=True); ax.set_yticks(np.arange(-.5, len(comps), 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("Fitness improvement of CAMNO (%)", color=INK2)
    cb.outline.set_visible(False)
    fig.tight_layout()
    save(fig, "fig_improvement")


def fig_scalability(df):
    """Mean wall-clock time per run versus the number of tasks (log-log scale)."""
    rt = df.groupby(["workload", "algorithm"]).runtime_s.mean()
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    xs = [NTASK[w] for w in WLS]
    for a in BASELINES + ["MNO", "CAMNO"]:
        ys = [rt[(w, a)] for w in WLS]
        ax.plot(xs, ys, color=colour(a), lw=2 if a in ("CAMNO", "MNO") else 1, marker="o",
                ms=4, mec=SURFACE, mew=1, zorder=3 if a == "CAMNO" else 2)
        if a in ("CAMNO", "MNO"):
            ax.annotate(a, (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(xs); ax.set_xticklabels([str(x) for x in xs])
    ax.set_xlabel("Number of tasks"); ax.set_ylabel("Wall-clock time per run (s)")
    h = [plt.Line2D([], [], color=c, lw=lw) for c, lw in ((BLUE, 2), (ORANGE, 2), (CONTEXT, 1))]
    ax.legend(h, ["CAMNO", "MNO", "baselines"], frameon=False, loc="upper left")
    fig.tight_layout()
    save(fig, "fig_scalability")


def fig_ablation():
    """Relative loss of solution quality when a CAMNO component is removed (ablation suite)."""
    p = os.path.join(RES, "ablation_runs.csv")
    if not os.path.exists(p):
        return
    ab = pd.read_csv(p)
    variants = [v for v in dict.fromkeys(ab.algorithm) if v != "CAMNO (full)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.32 * len(variants) + 0.9), sharey=True)
    for ax, w in zip(axes, ["medium", "large"]):
        d = ab[ab.workload == w]
        full = d[d.algorithm == "CAMNO (full)"].fitness.mean()
        delta = [(d[d.algorithm == v].fitness.mean() - full) / full * 100 for v in variants]
        y = np.arange(len(variants))[::-1]
        ax.barh(y, delta, height=0.55, color=BLUE, edgecolor=SURFACE, linewidth=1)
        for yi, v in zip(y, delta):
            v_txt = 0.0 if abs(v) < 0.05 else v          # avoid printing "-0.0%"
            ax.text(max(v, 0) + 0.4, yi, f"{v_txt:+.1f}%", va="center", ha="left", fontsize=7, color=INK2)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(variants, fontsize=7.5)
        ax.set_title(f"{WL_SHORT[w]} workload", loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-2, max(delta) * 1.22 + 1)
    fig.supxlabel("Change in mean fitness when the component is removed (% vs. full CAMNO; positive = component helps)",
                  fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig_ablation")


def fig_operators():
    """Adaptive nutrient allocation and network contraction in single runs.

    CAMNO is re-run once on the medium and the x-large instance and the
    operator-selection probabilities recorded during the run are drawn as a
    stacked area chart.
    """
    from cloud_env import generate_workload
    from fast_env import FastCloudEnv, BudgetedProblem
    from camno import CAMNO, CAMNOConfig, OPS
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    labels = ["G1 translocation", "G2 anastomosis", "G3 chemotropic growth", "G4 deadline chemotaxis", "G5 Lévy spores"]
    for ax, (w, n, m) in zip(axes, [("medium", 200, 20), ("xlarge", 1000, 60)]):
        env = FastCloudEnv(*generate_workload(n, m, 42))
        pb = BudgetedProblem(env, NFE[w])
        alg = CAMNO(pb, CAMNOConfig(), seed=1000)
        alg.run()
        H = np.array(alg.op_hist)
        # smooth with a moving average for readability
        k = max(1, len(H) // 60)
        Hs = np.array([H[max(0, i - k):i + 1].mean(axis=0) for i in range(len(H))])
        x = np.linspace(0, 100, len(H))
        ax.stackplot(x, Hs.T, colors=CAT[:5], edgecolor=SURFACE, linewidth=0.6)
        ax.set_xlim(0, 100); ax.set_ylim(0, 1)
        ax.set_title(f"{WL_SHORT[w]} workload (one run)", loc="left")
        ax.set_xlabel("Evaluations used (%)")
        ax.grid(False)
    axes[0].set_ylabel("Operator selection probability")
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in CAT[:5]]
    fig.legend(h, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, "fig_operators")


def main():
    """Generate all figures for which the required result files are available."""
    df = pd.read_csv(os.path.join(RES, "main_runs.csv"))
    heur = pd.read_csv(os.path.join(RES, "heuristic_runs.csv"))
    fig_convergence(df, heur)
    fig_boxplots(df)
    fig_tradeoff(df)
    fig_scalability(df)
    if os.path.exists(os.path.join(RES, "friedman_ranks.csv")):
        fig_friedman()
        fig_improvement_heatmap()
    fig_ablation()
    if "--no-ops" not in sys.argv:
        fig_operators()


if __name__ == "__main__":
    main()
