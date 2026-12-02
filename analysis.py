"""
Statistical analysis and LaTeX table generation
===============================================

Reads ``<RESULTS_DIR>/*_runs.csv`` (produced by ``benchmark.py``) and writes

* ``<RESULTS_DIR>/summary_main.csv``, ``stats_main.csv``, ``friedman_posthoc.csv``,
  ``friedman_ranks.csv``, ``convergence_speed.csv``, ``analysis_summary.json``;
* ``<TABLES_DIR>/*.tex`` -- every number quoted in the manuscript is generated
  here, so that tables and text stay consistent with the raw results.

The directories are taken from the environment variables ``CAMNO_RESULTS_DIR``
and ``CAMNO_TABLES_DIR`` (see "Directory configuration" below).

Statistical procedures
----------------------
* Wilcoxon rank-sum test (Mann-Whitney U, two-sided) of CAMNO against each
  competitor, with Holm-Bonferroni correction across the competitors of each
  workload.
* Vargha-Delaney A12 effect size  (P[CAMNO better] + 0.5 P[tie]).
* Friedman test over blocks = (workload, run), with Iman-Davenport correction
  and Holm post-hoc comparison against CAMNO as the control method
  (Demsar, JMLR 7, 2006).

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations

import json
import os
import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Directory configuration
# ---------------------------------------------------------------------------
# No machine-specific location is hard-coded.  Input/output directories are read
# from the environment variables CAMNO_RESULTS_DIR and CAMNO_TABLES_DIR; if unset,
# "results" and "tables" sub-directories next to this script are used.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("CAMNO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))
TAB = os.environ.get("CAMNO_TABLES_DIR", os.path.join(SCRIPT_DIR, "tables"))

# ---------------------------------------------------------------------------
# Study constants
# ---------------------------------------------------------------------------
WLS = ["small", "medium", "large", "xlarge"]
WL_LABEL = {"small": "Small (50$\\times$10)", "medium": "Medium (200$\\times$20)",
            "large": "Large (500$\\times$40)", "xlarge": "X-large (1000$\\times$60)"}
ALGS = ["CAMNO", "MNO", "RIME", "COA", "HO", "SBOA", "EEFO", "APO", "SFOA", "MSO"]
BASELINES = ["RIME", "COA", "HO", "SBOA", "EEFO", "APO", "SFOA", "MSO"]
CTRL = "CAMNO"                       # control method of all pairwise comparisons
WL_SHORT = {"small": "Small", "medium": "Medium", "large": "Large", "xlarge": "X-large"}


# ------------------------------------------------------------------ helpers
def holm(p):
    """Holm-Bonferroni step-down adjustment of a vector of p-values.

    Returns the adjusted p-values in the original order; monotonicity is
    enforced by a running maximum and values are capped at one.
    """
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def a12(x, y):
    """Vargha-Delaney A12 effect size for minimisation.

    Returns the probability that a value drawn from ``x`` is smaller (better)
    than one drawn from ``y``, counting ties as one half.
    """
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] < y[None, :]).sum()
    eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))


def fmt(v, d=2):
    """Format ``v`` with ``d`` decimals."""
    return f"{v:.{d}f}"


def sci(p):
    """Format a p-value as math-mode LaTeX (without surrounding dollar signs)."""
    if p < 1e-300:
        return r"<10^{-300}"
    if p < 1e-4:
        e = int(np.floor(np.log10(p)))
        return f"{p / 10 ** e:.1f}\\times10^{{{e}}}"
    return f"{p:.4f}"


def sct(p):
    """Format a p-value for text-mode table cells (math mode enclosed in dollar signs)."""
    return f"${sci(p)}$"


def load(suite):
    """Load ``<suite>_runs.csv`` as a DataFrame, or return None if it does not exist."""
    path = os.path.join(RES, f"{suite}_runs.csv")
    return pd.read_csv(path) if os.path.exists(path) else None


def load_traces(suite):
    """Load the convergence traces of a suite.

    Returns
    -------
    dict
        Mapping ``(workload, algorithm) -> array of shape (n_runs, n_checkpoints)``;
        empty if the trace file does not exist.
    """
    path = os.path.join(RES, f"{suite}_traces.jsonl")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as fh:
        for line in fh:
            d = json.loads(line)
            out.setdefault((d["workload"], d["algorithm"]), []).append(d["trace"])
    return {k: np.array(v) for k, v in out.items()}


def write(name, text):
    """Write ``text`` to ``<TABLES_DIR>/<name>``, creating the directory if necessary."""
    os.makedirs(TAB, exist_ok=True)
    with open(os.path.join(TAB, name), "w") as fh:
        fh.write(text)


# ------------------------------------------------------------- main suite
METRICS = ["fitness", "makespan", "sla_violation_rate", "resource_utilization",
           "deadline_satisfaction", "load_balance", "cost", "throughput", "runtime_s"]


def summarise(df):
    """Descriptive statistics (mean, sample std, median, best, worst, n) per workload, algorithm and metric."""
    g = df.groupby(["workload", "algorithm"])
    rows = []
    for (wl, alg), d in g:
        for m in METRICS:
            v = d[m].values
            rows.append(dict(workload=wl, algorithm=alg, metric=m, mean=v.mean(), std=v.std(ddof=1),
                             median=np.median(v), best=v.min(), worst=v.max(), n=len(v)))
    return pd.DataFrame(rows)


def pairwise(df, metric="fitness"):
    """Pairwise comparison of the control method (CAMNO) against every competitor.

    For each workload, a two-sided Mann-Whitney U test is applied, the p-values
    are Holm-adjusted across the competitors, and the A12 effect size as well
    as the relative improvement of the mean are reported.  The column ``sign``
    is ``+`` (CAMNO significantly better), ``-`` (significantly worse) or ``=``
    (no significant difference at alpha = 0.05).
    """
    rows = []
    for wl in WLS:
        d = df[df.workload == wl]
        c = d[d.algorithm == CTRL][metric].values
        comps = [a for a in ALGS if a != CTRL and a in set(d.algorithm)]
        ps, recs = [], []
        for a in comps:
            o = d[d.algorithm == a][metric].values
            p = stats.mannwhitneyu(c, o, alternative="two-sided").pvalue
            ps.append(p)
            recs.append(dict(workload=wl, competitor=a, metric=metric, camno_mean=c.mean(), comp_mean=o.mean(),
                             camno_median=np.median(c), comp_median=np.median(o), p_value=p, A12=a12(c, o),
                             improvement_pct=(o.mean() - c.mean()) / abs(o.mean()) * 100))
        adj = holm(ps)
        for r, pa in zip(recs, adj):
            r["p_holm"] = pa
            better = r["camno_median"] < r["comp_median"]
            r["sign"] = "+" if (pa < 0.05 and better) else ("-" if (pa < 0.05 and not better) else "=")
            rows.append(r)
    return pd.DataFrame(rows)


def friedman(df, algs=ALGS, metric="fitness"):
    """Friedman test with Iman-Davenport correction and Holm post-hoc tests.

    Blocks are the (workload, run) pairs.  Post-hoc comparisons use z-tests of
    the mean-rank differences against the control method; the Nemenyi critical
    difference is also returned when it can be computed.

    Returns
    -------
    dict
        Test statistics (``n``, ``k``, ``chi2``, ``p``, ``ff``, ``p_ff``), the mean
        ranks, the post-hoc table, the per-workload mean ranks and ``cd``.
    """
    piv = df.pivot_table(index=["workload", "run"], columns="algorithm", values=metric)[algs].dropna()
    R = piv.rank(axis=1, method="average")
    n, k = piv.shape
    chi2, p = stats.friedmanchisquare(*[piv[a].values for a in algs])
    ff = (n - 1) * chi2 / (n * (k - 1) - chi2)                 # Iman-Davenport
    p_ff = stats.f.sf(ff, k - 1, (k - 1) * (n - 1))
    mr = R.mean()
    se = np.sqrt(k * (k + 1) / (6.0 * n))                      # standard error of a rank difference
    comps = [a for a in algs if a != CTRL]
    z = [(mr[a] - mr[CTRL]) / se for a in comps]
    pz = [2 * stats.norm.sf(abs(v)) for v in z]
    adj = holm(pz)
    per_wl = R.groupby(level=0).mean()
    cd = None
    try:
        q = stats.studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2)  # Nemenyi
        cd = q * se
    except Exception:
        pass
    post = pd.DataFrame(dict(algorithm=comps, mean_rank=[mr[a] for a in comps], z=z, p=pz, p_holm=adj))
    return dict(n=n, k=k, chi2=chi2, p=p, ff=ff, p_ff=p_ff, mean_rank=mr, post=post, per_wl=per_wl, cd=cd)


def latex_fitness_table(summ, pw, heur):
    """Write the main fitness table (``tab_fitness.tex``).

    Cells show mean +/- standard deviation; the best mean per workload is set
    in bold and the significance sign against CAMNO is appended.  The last row
    summarises the win/tie/loss counts of CAMNO.
    """
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Best fitness (mean $\pm$ standard deviation over 30 independent runs; lower is better) "
             r"under identical NFE budgets. The best mean per workload is in bold. "
             r"$+/=/-$: CAMNO is significantly better / statistically equivalent / significantly worse "
             r"(Wilcoxon rank-sum, Holm-corrected, $\alpha=0.05$). Deterministic list-scheduling "
             r"heuristics are listed for reference.}",
             r"\label{tab:fitness}", r"\small", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{l" + "c" * len(WLS) + "}", r"\toprule",
             "Algorithm & " + " & ".join(WL_LABEL[w] for w in WLS) + r" \\", r"\midrule"]
    best = {w: summ[(summ.workload == w) & (summ.metric == "fitness")]["mean"].min() for w in WLS}
    for a in ALGS:
        cells = []
        for w in WLS:
            s = summ[(summ.workload == w) & (summ.algorithm == a) & (summ.metric == "fitness")]
            if s.empty:
                cells.append("--"); continue
            m, sd = s["mean"].iloc[0], s["std"].iloc[0]
            txt = f"{m:.2f} $\\pm$ {sd:.2f}"
            if np.isclose(m, best[w]):
                txt = r"\textbf{" + txt + "}"
            if a != CTRL:
                sg = pw[(pw.workload == w) & (pw.competitor == a)]["sign"].iloc[0]
                txt += f" ({'$' + sg + '$'})"
            cells.append(txt)
        name = r"\textbf{CAMNO (proposed)}" if a == CTRL else (r"MNO (original)" if a == "MNO" else a)
        lines.append(name + " & " + " & ".join(cells) + r" \\")
        if a == "MNO":
            lines.append(r"\midrule")
    lines.append(r"\midrule")
    if heur is not None:
        for h in ["MCT", "Min-Min", "Max-Min"]:
            cells = []
            for w in WLS:
                v = heur[(heur.workload == w) & (heur.algorithm == h)]["fitness"].iloc[0]
                cells.append(f"{v:.2f}")
            lines.append(h + " (deterministic) & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    # win/tie/loss row
    wtl = []
    for w in WLS:
        p = pw[pw.workload == w]
        wtl.append(f"{(p.sign == '+').sum()}/{(p.sign == '=').sum()}/{(p.sign == '-').sum()}")
    lines.append(r"CAMNO $+/=/-$ & " + " & ".join(wtl) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    write("tab_fitness.tex", "\n".join(lines))


def latex_metric_tables(summ):
    """Write the table of secondary scheduling metrics (``tab_metrics.tex``).

    ``spec`` lists, for each metric, its column label, the display scale, the
    number of decimals and whether lower values are preferred.
    """
    spec = [("makespan", "Makespan (s)", 1, 2, True), ("sla_violation_rate", "SLA viol. (\\%)", 100, 1, True),
            ("resource_utilization", "Util. (\\%)", 100, 1, False), ("load_balance", "Load bal.", 1, 3, False),
            ("cost", "Cost (\\$)", 1, 2, True), ("throughput", "Thr. (tasks/s)", 1, 2, False),
            ("runtime_s", "Time (s)", 1, 2, True)]
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Scheduling quality of the best schedule found in each run (mean over 30 runs). "
             r"Arrows give the preferred direction; the best value per workload and metric is in bold. "
             r"Time is the wall-clock time of one complete optimisation run.}",
             r"\label{tab:metrics}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{ll" + "r" * len(spec) + "}", r"\toprule",
             "Workload & Algorithm & " + " & ".join(
                 f"{lab} $\\{'downarrow' if low else 'uparrow'}$" for _, lab, _, _, low in spec) + r" \\",
             r"\midrule"]
    for w in WLS:
        best = {}
        for m, _, sc, _, low in spec:
            vals = summ[(summ.workload == w) & (summ.metric == m)]["mean"]
            best[m] = vals.min() if low else vals.max()
        for i, a in enumerate(ALGS):
            cells = []
            for m, _, sc, dg, low in spec:
                s = summ[(summ.workload == w) & (summ.algorithm == a) & (summ.metric == m)]
                v = s["mean"].iloc[0]
                t = f"{v * sc:.{dg}f}"
                if np.isclose(v, best[m]) and m != "runtime_s":
                    t = r"\textbf{" + t + "}"
                cells.append(t)
            wl = (r"\multirow{10}{*}{\rotatebox{90}{" + WL_SHORT[w] + "}}") if i == 0 else ""
            nm = r"\textbf{CAMNO}" if a == CTRL else a
            lines.append(f"{wl} & {nm} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if w != WLS[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table*}", ""]
    write("tab_metrics.tex", "\n".join(lines))


def latex_stats_table(pw):
    """Write the pairwise-test table (``tab_stats.tex``): Holm-adjusted p, A12 and improvement."""
    lines = [r"\begin{table*}[!t]", r"\centering",
             r"\caption{Pairwise tests of CAMNO against each competitor on the fitness of 30 runs: "
             r"Holm-adjusted $p$-values of the two-sided Wilcoxon rank-sum test, Vargha--Delaney "
             r"$\hat{A}_{12}$ effect size (probability that a CAMNO run beats a competitor run; "
             r"$\hat A_{12}\geq0.71$ is a large effect) and the relative improvement of the mean. With 30 runs "
             r"per algorithm, $2.7\times10^{-10}$ is the smallest attainable Holm-adjusted $p$-value "
             r"(complete separation of the two samples).}",
             r"\label{tab:stats}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{l" + "rrr" * len(WLS) + "}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{3}{c}{" + WL_SHORT[w] + "}" for w in WLS) + r" \\",
             " ".join(r"\cmidrule(lr){%d-%d}" % (2 + 3 * i, 4 + 3 * i) for i in range(len(WLS))),
             "Competitor & " + " & ".join([r"$p_{\mathrm{Holm}}$ & $\hat A_{12}$ & Impr.\,\%"] * len(WLS)) + r" \\",
             r"\midrule"]
    for a in [x for x in ALGS if x != CTRL]:
        cells = []
        for w in WLS:
            r = pw[(pw.workload == w) & (pw.competitor == a)].iloc[0]
            cells += [sct(r.p_holm), f"{r.A12:.2f}", f"{r.improvement_pct:.1f}"]
        lines.append(a + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table*}", ""]
    write("tab_stats.tex", "\n".join(lines))


def latex_friedman_table(fr):
    """Write the Friedman ranking table (``tab_friedman.tex``) from the output of ``friedman``."""
    mr = fr["mean_rank"].sort_values()
    post = fr["post"].set_index("algorithm")
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Friedman ranking over $n=%d$ blocks (4 workloads $\times$ 30 runs, $k=%d$ algorithms). "
             r"$\chi^2_F=%.1f$ ($p=%s$); Iman--Davenport $F_F=%.1f$ ($p%s$). Post-hoc: Holm-corrected "
             r"$z$-tests against CAMNO as control.}" % (fr["n"], fr["k"], fr["chi2"], sci(fr["p"]),
                                                        fr["ff"], ("=" + sci(fr["p_ff"])) if fr["p_ff"] >= 1e-300 else "<10^{-300}"),
             r"\label{tab:friedman}", r"\small",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Algorithm & Mean rank & S & M & L & XL & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
    for a in mr.index:
        pwl = [f"{fr['per_wl'].loc[w, a]:.2f}" for w in WLS]
        ph = "--" if a == CTRL else sct(post.loc[a, "p_holm"])
        nm = r"\textbf{CAMNO}" if a == CTRL else a
        lines.append(f"{nm} & {mr[a]:.2f} & " + " & ".join(pwl) + f" & {ph}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_friedman.tex", "\n".join(lines))


# ------------------------------------------------------------ other suites
def latex_ablation(df):
    """Write the ablation table (``tab_ablation.tex``) and return the per-variant statistics.

    Each variant is compared with the full model by a Holm-corrected
    Mann-Whitney U test; ``Delta`` is the relative change of the mean fitness.
    """
    names = list(dict.fromkeys(df.algorithm))
    order = ["CAMNO (full)"] + [n for n in names if n != "CAMNO (full)"]
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Ablation study (15 runs each). $\Delta$ is the change in mean fitness relative to the "
             r"full model (positive = worse); $p$ is the Holm-corrected Wilcoxon rank-sum test against the full model.}",
             r"\label{tab:ablation}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Medium} & \multicolumn{3}{c}{Large} \\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Variant & Fitness & $\Delta$\% & $p$ & Fitness & $\Delta$\% & $p$ \\", r"\midrule"]
    res = {}
    for w in ["medium", "large"]:
        d = df[df.workload == w]
        full = d[d.algorithm == "CAMNO (full)"].fitness.values
        ps = []
        for n in order[1:]:
            v = d[d.algorithm == n].fitness.values
            ps.append(stats.mannwhitneyu(full, v, alternative="two-sided").pvalue)
        adj = dict(zip(order[1:], holm(ps)))
        for n in order:
            v = d[d.algorithm == n].fitness.values
            res[(w, n)] = (v.mean(), v.std(ddof=1), (v.mean() - full.mean()) / full.mean() * 100, adj.get(n))
    for n in order:
        cells = []
        for w in ["medium", "large"]:
            m, s, dl, p = res[(w, n)]
            cells += [f"{m:.2f}$\\pm${s:.2f}", "--" if p is None else f"{dl:+.1f}", "--" if p is None else sct(p)]
        lines.append(n + " & " + " & ".join(cells) + r" \\")
        if n == "CAMNO (full)":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_ablation.tex", "\n".join(lines))
    return res


def latex_fairness(main, seeded, extended):
    """Write the fairness-control table (``tab_fairness.tex``): heuristic-seeded and 3x-NFE baselines."""
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Fairness controls (mean fitness, 15 runs). \emph{Seeded}: every baseline starts from the "
             r"same heuristic inoculum as CAMNO. \emph{3$\times$NFE}: every baseline receives three times "
             r"CAMNO's evaluation budget. CAMNO uses its standard budget (30-run mean).}",
             r"\label{tab:fairness}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             r" & \multicolumn{2}{c}{Medium} & \multicolumn{2}{c}{Large} \\ \cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"Algorithm & Seeded & 3$\times$NFE & Seeded & 3$\times$NFE \\", r"\midrule"]
    for a in BASELINES:
        cells = []
        for w in ["medium", "large"]:
            s = seeded[(seeded.workload == w) & (seeded.algorithm == a)].fitness
            e = extended[(extended.workload == w) & (extended.algorithm == a)].fitness
            cells += [f"{s.mean():.2f}" if len(s) else "--", f"{e.mean():.2f}" if len(e) else "--"]
        lines.append(a + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    cm = [main[(main.workload == w) & (main.algorithm == CTRL)].fitness.mean() for w in ["medium", "large"]]
    lines.append(r"\textbf{CAMNO} (1$\times$NFE) & \multicolumn{2}{c}{\textbf{%.2f}} & \multicolumn{2}{c}{\textbf{%.2f}} \\"
                 % (cm[0], cm[1]))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_fairness.tex", "\n".join(lines))


def latex_legacy(main, legacy):
    """Write the table comparing the original study's baselines with MNO and CAMNO (``tab_legacy.tex``)."""
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{The original study's baselines re-run under the corrected protocol "
             r"(medium workload, 20\,000 NFE, 15 runs) next to the original MNO and CAMNO (30 runs).}",
             r"\label{tab:legacy}", r"\small",
             r"\begin{tabular}{lrrr}", r"\toprule",
             r"Algorithm & Fitness & Makespan (s) & SLA viol. (\%) \\", r"\midrule"]
    d = main[main.workload == "medium"]
    for a, nm in [("PSO", "PSO (as in original study)"), ("GWO", "GWO (as in original study)"),
                  ("WOA", "WOA (as in original study)"), ("GA", "GA (as in original study)"),
                  ("RS", "Pure random search")]:
        v = legacy[legacy.algorithm == a]
        if v.empty:
            continue
        lines.append(f"{nm} & {v.fitness.mean():.2f}$\\pm${v.fitness.std():.2f} & "
                     f"{v.makespan.mean():.2f} & {100 * v.sla_violation_rate.mean():.1f}" + r" \\")
    lines.append(r"\midrule")
    for a, nm in [("MNO", "MNO (original)"), ("CAMNO", r"\textbf{CAMNO}")]:
        v = d[d.algorithm == a]
        lines.append(f"{nm} & {v.fitness.mean():.2f}$\\pm${v.fitness.std():.2f} & "
                     f"{v.makespan.mean():.2f} & {100 * v.sla_violation_rate.mean():.1f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_legacy.tex", "\n".join(lines))


def latex_unseen(un):
    """Generalisation to fresh instances (never used while designing CAMNO).

    Writes ``tab_unseen.tex`` and returns the total number of significant wins
    ("+") of CAMNO over all competitors and instances.
    """
    insts = ["medium_s7", "medium_s2024", "large_s7", "large_s2024"]
    lab = {"medium_s7": "M, seed 7", "medium_s2024": "M, seed 2024", "large_s7": "L, seed 7",
           "large_s2024": "L, seed 2024"}
    lines = [r"\begin{table}[!t]", r"\centering",
             r"\caption{Generalisation to four fresh instances generated with instance seeds 7 and 2024 "
             r"(medium: 200$\times$20, large: 500$\times$40), which were never used while designing or "
             r"tuning CAMNO. Mean fitness over 10 runs; $+/=/-$ as in \cref{tab:fitness}.}",
             r"\label{tab:unseen}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{lrrrr}", r"\toprule",
             "Algorithm & " + " & ".join(lab[i] for i in insts) + r" \\", r"\midrule"]
    signs, best = {}, {}
    wins = 0
    for i in insts:
        d = un[un.workload == i]
        c = d[d.algorithm == CTRL].fitness.values
        comps = [a for a in ALGS if a != CTRL]
        ps = [stats.mannwhitneyu(c, d[d.algorithm == a].fitness.values, alternative="two-sided").pvalue
              for a in comps]
        adj = holm(ps)
        for a, pa in zip(comps, adj):
            better = np.median(c) < np.median(d[d.algorithm == a].fitness.values)
            sg = "+" if (pa < 0.05 and better) else ("-" if pa < 0.05 else "=")
            signs[(i, a)] = sg
            wins += sg == "+"
        best[i] = d.groupby("algorithm").fitness.mean().min()
    for a in ALGS:
        cells = []
        for i in insts:
            v = un[(un.workload == i) & (un.algorithm == a)].fitness.mean()
            t = f"{v:.2f}"
            if np.isclose(v, best[i]):
                t = r"\textbf{" + t + "}"
            if a != CTRL:
                t += f" (${signs[(i, a)]}$)"
            cells.append(t)
        nm = r"\textbf{CAMNO}" if a == CTRL else a
        lines.append(nm + " & " + " & ".join(cells) + r" \\")
        if a == "MNO":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    write("tab_unseen.tex", "\n".join(lines))
    return wins


def convergence_stats(main, traces):
    """NFE fraction at which CAMNO's mean curve reaches each competitor's final mean."""
    rows = []
    for w in WLS:
        c = traces.get((w, CTRL))
        if c is None:
            continue
        cm = c.mean(axis=0)
        for a in ALGS[1:]:
            o = traces.get((w, a))
            if o is None:
                continue
            target = o.mean(axis=0)[-1]                    # competitor's final mean fitness
            hit = np.flatnonzero(cm <= target)
            frac = (hit[0] + 1) / len(cm) if len(hit) else np.nan
            rows.append(dict(workload=w, competitor=a, final_mean=target, camno_nfe_fraction=frac))
    return pd.DataFrame(rows)


# Capitalised workload names used to build LaTeX macro names.
CAP = {"small": "Small", "medium": "Medium", "large": "Large", "xlarge": "Xlarge"}


def numbers_tex(m, summ, pwf, fr, heur, cs, extra=None):
    """Write LaTeX macros for every number quoted in the narrative (``numbers.tex``).

    Each macro is defined as ``\\newcommand{\\Name}{value}``, so the manuscript
    text can reference results symbolically instead of by hand-typed numbers.
    """
    L = ["% Generated by analysis.py -- do not edit manually"]
    def mac(name, val):
        L.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    from cloud_env import generate_workload
    from fast_env import FastCloudEnv
    import benchmark as B
    # Number of deadline-bearing tasks per workload
    for w in WLS:
        n, mm, s, _ = B.WORKLOADS[w]
        env = FastCloudEnv(*generate_workload(n, mm, s))
        mac(f"DL{w}", int(env.has_dl.sum()))
    imp_best, imp_mno = [], []
    for w in WLS:
        f = summ[(summ.workload == w) & (summ.metric == "fitness")].set_index("algorithm")["mean"]
        bb = min(BASELINES, key=lambda a: f[a])           # best competing baseline on this workload
        ib = (f[bb] - f[CTRL]) / f[bb] * 100
        im = (f["MNO"] - f[CTRL]) / f["MNO"] * 100
        mct = heur[(heur.workload == w) & (heur.algorithm == "MCT")].fitness.iloc[0]
        imc = (mct - f[CTRL]) / mct * 100
        imp_best.append(ib); imp_mno.append(im)
        mac(f"BestBase{CAP[w]}", bb)
        mac(f"ImpBest{CAP[w]}", f"{ib:.1f}")
        mac(f"ImpMNO{CAP[w]}", f"{im:.1f}")
        mac(f"ImpMCT{CAP[w]}", f"{imc:.1f}")
        mac(f"Fit{CAP[w]}", f"{f[CTRL]:.2f}")
        mac(f"FitMNO{CAP[w]}", f"{f['MNO']:.2f}")
        mac(f"FitBest{CAP[w]}", f"{f[bb]:.2f}")
        mac(f"FitMCT{CAP[w]}", f"{mct:.2f}")
        mk = summ[(summ.workload == w) & (summ.metric == "makespan")].set_index("algorithm")["mean"]
        sv = summ[(summ.workload == w) & (summ.metric == "sla_violation_rate")].set_index("algorithm")["mean"]
        mac(f"Mk{CAP[w]}", f"{mk[CTRL]:.2f}"); mac(f"MkBest{CAP[w]}", f"{mk[bb]:.2f}")
        mac(f"MkMNO{CAP[w]}", f"{mk['MNO']:.2f}")
        mac(f"Sla{CAP[w]}", f"{100 * sv[CTRL]:.1f}"); mac(f"SlaBest{CAP[w]}", f"{100 * sv[bb]:.1f}")
        mac(f"SlaMNO{CAP[w]}", f"{100 * sv['MNO']:.1f}")
        mac(f"ImpMk{CAP[w]}", f"{(mk[bb] - mk[CTRL]) / mk[bb] * 100:.1f}")
        rt = summ[(summ.workload == w) & (summ.metric == "runtime_s")].set_index("algorithm")["mean"]
        mac(f"Rt{CAP[w]}", f"{rt[CTRL]:.1f}"); mac(f"RtMNO{CAP[w]}", f"{rt['MNO']:.1f}")
        mac(f"RtBaseMin{CAP[w]}", f"{rt[BASELINES].min():.1f}"); mac(f"RtBaseMax{CAP[w]}", f"{rt[BASELINES].max():.1f}")
        c = cs[(cs.workload == w) & (cs.competitor == bb)]
        if len(c):
            mac(f"Conv{CAP[w]}", f"{100 * c.camno_nfe_fraction.iloc[0]:.0f}")
        cm = cs[(cs.workload == w) & (cs.competitor == "MNO")]
        if len(cm):
            mac(f"ConvMNO{CAP[w]}", f"{100 * cm.camno_nfe_fraction.iloc[0]:.0f}")
        p = pwf[pwf.workload == w]
        mac(f"Wins{CAP[w]}", int((p.sign == "+").sum()))
        mac(f"MinAtw{CAP[w]}", f"{p.A12.min():.2f}")
    # Name(s) of the best baseline across workloads
    names = []
    for w in WLS:
        f = summ[(summ.workload == w) & (summ.metric == "fitness")].set_index("algorithm")["mean"]
        names.append(min(BASELINES, key=lambda a: f[a]))
    if len(set(names)) == 1:
        mac("BestBaseList", f"{names[0]} on all four workloads")
    else:
        mac("BestBaseList", ", ".join(names[:-1]) + f" and {names[-1]} for small, medium, large and x-large")
    # Aggregate quantities over all workloads
    mac("ImpBestMin", f"{min(imp_best):.1f}"); mac("ImpBestMax", f"{max(imp_best):.1f}")
    mac("ImpMNOMin", f"{min(imp_mno):.1f}"); mac("ImpMNOMax", f"{max(imp_mno):.1f}")
    mac("WinsTotal", int((pwf.sign == "+").sum()))
    mac("LossTotal", int((pwf.sign == "-").sum()))
    mac("MaxPHolm", sci(pwf.p_holm.max()))
    mac("MinAtw", f"{pwf.A12.min():.2f}")
    mac("FriedmanP", sci(fr["p"]))
    mac("FriedmanChi", f"{fr['chi2']:.1f}")
    mac("FriedmanN", fr["n"])
    mr = fr["mean_rank"].sort_values()
    mac("RankCAMNO", f"{mr[CTRL]:.2f}")
    mac("RankSecondName", mr.index[1]); mac("RankSecond", f"{mr.iloc[1]:.2f}")
    mac("RankMNO", f"{mr['MNO']:.2f}")
    mac("RankLastName", mr.index[-1]); mac("RankLast", f"{mr.iloc[-1]:.2f}")
    if extra:
        for k, v in extra.items():
            mac(k, v)
    write("numbers.tex", "\n".join(L) + "\n")


def suite_macros():
    """Macros for the ablation / fairness / legacy / unseen suites (if their results are present).

    Returns
    -------
    dict
        Mapping ``macro name -> value`` to be appended to ``numbers.tex``.
    """
    ex = {}
    ab, m = load("ablation"), load("main")
    if ab is not None:
        for w in ["medium", "large"]:
            d = ab[ab.workload == w]
            full = d[d.algorithm == "CAMNO (full)"].fitness.mean()
            ex[f"AblFull{CAP[w]}"] = f"{full:.2f}"
            # Variant name -> macro suffix
            keys = {"w/o inoculation (C1)": "Inoc", "w/o Physarum memory (C2,G1)": "Phys",
                    "w/o anastomosis (G2)": "Anas", "w/o chemotropism (G3)": "Chtr",
                    "w/o chemotaxis (G4)": "Chtx", "w/o Levy spores (G5)": "Levy",
                    "w/o adaptive allocation (C4)": "Adap", "w/o contraction (C5)": "Cont",
                    "w/o regeneration (C6)": "Regn", "black-box CAMNO": "BB",
                    "CAMNO-core (C2,G1,G3,C4,C6)": "Core"}
            for name, k in keys.items():
                v = d[d.algorithm == name].fitness
                if len(v):
                    ex[f"Abl{k}{CAP[w]}"] = f"{(v.mean() - full) / full * 100:+.1f}"
                    ex[f"AblFit{k}{CAP[w]}"] = f"{v.mean():.2f}"
        # black-box CAMNO vs the best main-suite baseline
        if m is not None:
            tr_ab, tr_m = load_traces("ablation"), load_traces("main")
            for w in ["medium", "large"]:
                g = m[m.workload == w].groupby("algorithm").fitness.mean()
                bb_name = g[BASELINES].idxmin()
                v = ab[(ab.workload == w) & (ab.algorithm == "black-box CAMNO")].fitness.mean()
                ex[f"BBImp{CAP[w]}"] = f"{(g[bb_name] - v) / g[bb_name] * 100:.1f}"
                ex[f"BBBest{CAP[w]}"] = bb_name
                c = tr_ab.get((w, "black-box CAMNO"))
                if c is not None:
                    cm = c.mean(axis=0)
                    target = tr_m[(w, bb_name)].mean(axis=0)[-1]
                    hit = np.flatnonzero(cm <= target)
                    ex[f"BBConv{CAP[w]}"] = f"{(hit[0] + 1) if len(hit) else 100}"
    # Fairness controls: heuristic-seeded and extended-budget baselines
    s, e = load("seeded"), load("extended")
    if m is not None:
        for w in ["medium", "large"]:
            cm = m[(m.workload == w) & (m.algorithm == CTRL)].fitness.mean()
            for suite, df, tag in [("seeded", s, "Seed"), ("extended", e, "Ext")]:
                if df is None:
                    continue
                g = df[df.workload == w].groupby("algorithm").fitness.mean()
                if len(g):
                    rt = df[df.workload == w].groupby("algorithm").runtime_s.mean()
                    ex[f"{tag}RtMin{CAP[w]}"] = f"{rt.min():.1f}"
                    ex[f"{tag}RtMax{CAP[w]}"] = f"{rt.max():.1f}"
                    ex[f"{tag}Worst{CAP[w]}"] = f"{g.max():.2f}"
                    ex[f"{tag}BestName{CAP[w]}"] = g.idxmin()
                    ex[f"{tag}Best{CAP[w]}"] = f"{g.min():.2f}"
                    ex[f"{tag}Gap{CAP[w]}"] = f"{(g.min() - cm) / g.min() * 100:.1f}"
    # Legacy baselines of the original study
    lg = load("legacy")
    if lg is not None:
        g = lg.groupby("algorithm").fitness.mean()
        for a in g.index:
            ex[f"Leg{a}"] = f"{g[a]:.2f}"
        if m is not None:
            cm = m[(m.workload == "medium") & (m.algorithm == CTRL)].fitness.mean()
            for a in ["GA", "RS"]:
                if a in g.index:
                    ex[f"LegImp{a}"] = f"{(g[a] - cm) / g[a] * 100:.1f}"
    # Generalisation to unseen instances
    un = load("unseen")
    if un is not None and len(set(un.workload)) == 4:
        ex["UnseenWins"] = latex_unseen(un)
        imps = []
        for i in sorted(set(un.workload)):
            g = un[un.workload == i].groupby("algorithm").fitness.mean()
            bb = g[BASELINES].min()
            imps.append((bb - g[CTRL]) / bb * 100)
        ex["UnseenImpMin"] = f"{min(imps):.1f}"; ex["UnseenImpMax"] = f"{max(imps):.1f}"
    return ex


def main():
    """Run the complete analysis pipeline for all suites whose result files exist."""
    out = {}
    m = load("main")
    heur = load("heuristic")
    if m is not None:
        # Main suite: summary statistics, pairwise tests, Friedman test and tables
        summ = summarise(m); summ.to_csv(os.path.join(RES, "summary_main.csv"), index=False)
        pw = pd.concat([pairwise(m, k) for k in ["fitness", "makespan", "sla_violation_rate"]])
        pw.to_csv(os.path.join(RES, "stats_main.csv"), index=False)
        pwf = pw[pw.metric == "fitness"]
        fr = friedman(m)
        fr["post"].to_csv(os.path.join(RES, "friedman_posthoc.csv"), index=False)
        pd.DataFrame({"mean_rank": fr["mean_rank"]}).to_csv(os.path.join(RES, "friedman_ranks.csv"))
        latex_fitness_table(summ, pwf, heur)
        latex_metric_tables(summ)
        latex_stats_table(pwf)
        latex_friedman_table(fr)
        cs = convergence_stats(m, load_traces("main"))
        cs.to_csv(os.path.join(RES, "convergence_speed.csv"), index=False)
        extra = suite_macros()
        numbers_tex(m, summ, pwf, fr, heur, cs, extra)
        out["friedman"] = {k: (float(v) if np.isscalar(v) else None) for k, v in fr.items()
                           if k in ("n", "k", "chi2", "p", "ff", "p_ff", "cd")}
        print("Friedman:", out["friedman"])
        print(fr["mean_rank"].sort_values())
        print(pwf[["workload", "competitor", "improvement_pct", "p_holm", "A12", "sign"]].to_string())
    # Supplementary suites
    ab = load("ablation")
    if ab is not None:
        latex_ablation(ab)
    s, e = load("seeded"), load("extended")
    if m is not None and s is not None and e is not None:
        latex_fairness(m, s, e)
    lg = load("legacy")
    if m is not None and lg is not None:
        latex_legacy(m, lg)
    with open(os.path.join(RES, "analysis_summary.json"), "w") as fh:
        json.dump(out, fh, indent=2, default=float)


if __name__ == "__main__":
    main()
