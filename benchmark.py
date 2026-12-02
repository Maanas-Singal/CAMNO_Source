"""
Benchmark runner (equal-NFE comparative study)
==============================================

Runs every algorithm of the study under an identical budget of objective
function evaluations (NFE) and stores one CSV row per independent run, plus the
corresponding convergence trace.

Suites
------
main      CAMNO vs original MNO vs eight 2023-2025 metaheuristics, 4 workloads x 30 runs
ablation  CAMNO component knock-outs (medium, large) x 15 runs
unseen    all algorithms on four fresh instances (instance seeds 7, 2024) x 10 runs
seeded    baselines given the same heuristic inoculum as CAMNO (medium, large) x 15 runs
extended  baselines given 3x the NFE budget (medium, large) x 15 runs
legacy    the original study's PSO/GWO/WOA/GA under the same protocol (medium) x 15 runs
heuristic deterministic list schedulers MCT / Min-Min / Max-Min (one run each)

Usage
-----
    python benchmark.py [suite ...]      (default: all suites)

Results are appended to ``<RESULTS_DIR>/<suite>_runs.csv`` and the convergence
traces to ``<RESULTS_DIR>/<suite>_traces.jsonl``; interrupted experiments are
resumed automatically.  ``<RESULTS_DIR>`` is taken from the environment
variable ``CAMNO_RESULTS_DIR`` (see "Directory configuration" below).

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations

import csv
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

# Make the sibling modules importable regardless of the working directory.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

from cloud_env import generate_workload
from fast_env import FastCloudEnv, BudgetedProblem, BudgetExhausted
from sota_baselines import BASELINES
from camno import CAMNO, CAMNOConfig
from heuristics import HEURISTICS, mct, min_min, max_min, randomized_mct
from mno import MNOAlgorithm, MNOConfig

# ---------------------------------------------------------------------------
# Directory configuration
# ---------------------------------------------------------------------------
# No machine-specific location is hard-coded.  The output directory is read
# from the environment variable CAMNO_RESULTS_DIR; if it is not set, a
# "results" sub-directory next to this script is used.
RESULTS = os.environ.get("CAMNO_RESULTS_DIR", os.path.join(SCRIPT_DIR, "results"))

# ---------------------------------------------------------------------------
# Experimental protocol
# ---------------------------------------------------------------------------
POP = 30                           # population size shared by all algorithms
WORKLOADS = {                      # n_tasks, n_vms, instance seed, NFE budget
    "small":  (50, 10, 42, 10_000),
    "medium": (200, 20, 42, 20_000),
    "large":  (500, 40, 42, 30_000),
    "xlarge": (1000, 60, 42, 40_000),
}
UNSEEN = {                         # fresh instances never used during CAMNO's design/tuning
    "medium_s7":    (200, 20, 7, 20_000),
    "medium_s2024": (200, 20, 2024, 20_000),
    "large_s7":     (500, 40, 7, 30_000),
    "large_s2024":  (500, 40, 2024, 30_000),
}
ALL_WL = {**WORKLOADS, **UNSEEN}
RUN_SEEDS = [1000 + r for r in range(30)]          # one seed per independent run
MAIN_ALGS = ["CAMNO", "MNO", "RIME", "COA", "HO", "SBOA", "EEFO", "APO", "SFOA", "MSO"]

# Ablation variants: display name -> CAMNOConfig overrides.
ABLATIONS = {
    "CAMNO (full)": {},
    "w/o inoculation (C1)": dict(use_inoculation=False),
    "w/o Physarum memory (C2,G1)": dict(use_physarum=False),
    "w/o anastomosis (G2)": dict(use_anastomosis=False),
    "w/o chemotropism (G3)": dict(use_chemotropism=False),
    "w/o chemotaxis (G4)": dict(use_chemotaxis=False),
    "w/o Levy spores (G5)": dict(use_levy=False),
    "w/o adaptive allocation (C4)": dict(use_adaptive=False),
    "w/o contraction (C5)": dict(use_contraction=False),
    "w/o regeneration (C6)": dict(use_regeneration=False),
    "black-box CAMNO": dict(use_inoculation=False, use_chemotropism=False, use_chemotaxis=False),
    "CAMNO-core (C2,G1,G3,C4,C6)": dict(use_inoculation=False, use_anastomosis=False, use_chemotaxis=False,
                                        use_levy=False, use_contraction=False),
}

# Column layout of the result files.
FIELDS = ["suite", "workload", "algorithm", "run", "seed", "fitness", "makespan", "resource_utilization",
          "deadline_satisfaction", "sla_violation_rate", "throughput", "load_balance", "cost",
          "runtime_s", "nfe"]

_ENV = {}                          # per-process cache of generated problem instances


def get_env(wl):
    """Return the (cached) vectorised environment of workload ``wl``."""
    if wl not in _ENV:
        n, m, s, _ = ALL_WL[wl]
        _ENV[wl] = FastCloudEnv(*generate_workload(n, m, s))
    return _ENV[wl]


def inoculum(env, seed, k):
    """Heuristic seeds identical to CAMNO's inoculation (used for 'seeded' baselines).

    Parameters
    ----------
    env : FastCloudEnv
        Problem instance.
    seed : int
        Seed for the randomised-MCT seeds.
    k : int
        Number of seed assignments to return.
    """
    rng = np.random.default_rng(seed)
    seeds = [mct(env.ETC), min_min(env.ETC), max_min(env.ETC)]
    while len(seeds) < k:
        seeds.append(randomized_mct(env.ETC, rng, eps=0.15))
    return np.array(seeds[:k])


def run_one(job):
    """Execute a single independent run (worker function of the process pool).

    Parameters
    ----------
    job : tuple
        ``(suite, workload, algorithm, run_index, extra)`` where ``extra``
        may contain ``budget_mult`` (NFE multiplier), ``seeded`` (heuristic
        seeding of the baselines) or ``cfg`` (CAMNO configuration overrides).

    Returns
    -------
    tuple
        ``(row, trace)``: the result record (see ``FIELDS``) and the
        convergence trace as a list.
    """
    suite, wl, alg, r, extra = job
    env = get_env(wl)
    n, m, _, nfe = ALL_WL[wl]
    seed = RUN_SEEDS[r]
    budget = nfe * extra.get("budget_mult", 1)
    pb = BudgetedProblem(env, budget)
    t0 = time.perf_counter()
    try:
        if alg == "CAMNO" or suite == "ablation":
            CAMNO(pb, CAMNOConfig(**extra.get("cfg", {})), seed=seed).run()
        elif alg == "MNO":
            # The iteration limit is effectively infinite: the NFE budget terminates the run.
            cfg = MNOConfig(n_hyphae=POP, max_iterations=10 ** 9, n_tasks=n, n_vms=m, seed=seed)
            MNOAlgorithm(pb, cfg).optimize()
        elif alg in BASELINES:
            init = inoculum(env, seed, int(round(0.3 * POP))) if extra.get("seeded") else None
            BASELINES[alg](pb, POP, seed=seed, init_assignments=init).run()
        elif alg == "RS":                                   # pure random search reference
            rng = np.random.default_rng(seed)
            while True:
                pb.evaluate_batch(rng.integers(0, m, (POP, n)))
        elif alg in ("PSO", "GWO", "WOA", "GA"):
            import baselines as legacy
            C = {"PSO": (legacy.PSOAlgorithm, legacy.PSOConfig, "n_particles"),
                 "GWO": (legacy.GWOAlgorithm, legacy.GWOConfig, "n_wolves"),
                 "WOA": (legacy.WOAAlgorithm, legacy.WOAConfig, "n_whales"),
                 "GA": (legacy.GAAlgorithm, legacy.GAConfig, "pop_size")}[alg]
            cfg = C[1](**{C[2]: POP}, max_iterations=10 ** 9, n_tasks=n, n_vms=m, seed=seed)
            C[0](pb, cfg).optimize()
        else:
            raise ValueError(alg)
    except BudgetExhausted:
        pass                                                # normal termination: budget used up
    rt = time.perf_counter() - t0
    d = env.metrics(pb.best_x)
    row = dict(suite=suite, workload=wl, algorithm=alg, run=r, seed=seed, fitness=pb.best_f,
               makespan=d["makespan"], resource_utilization=d["util"], deadline_satisfaction=d["dsat"],
               sla_violation_rate=d["viol"], throughput=d["throughput"], load_balance=d["load_balance"],
               cost=d["cost"], runtime_s=rt, nfe=pb.nfe)
    return row, pb.finalize_trace().tolist()


def build_jobs(suite):
    """Enumerate all jobs of ``suite`` as ``(suite, workload, algorithm, run, extra)`` tuples."""
    jobs = []
    if suite == "main":
        for r in range(30):
            for wl in WORKLOADS:
                for a in MAIN_ALGS:
                    jobs.append((suite, wl, a, r, {}))
    elif suite == "ablation":
        for r in range(15):
            for wl in ("medium", "large"):
                for name, cfg in ABLATIONS.items():
                    jobs.append((suite, wl, name, r, {"cfg": cfg}))
    elif suite == "seeded":
        for r in range(15):
            for wl in ("medium", "large"):
                for a in BASELINES:
                    jobs.append((suite, wl, a, r, {"seeded": True}))
    elif suite == "extended":
        for r in range(15):
            for wl in ("medium", "large"):
                for a in BASELINES:
                    jobs.append((suite, wl, a, r, {"budget_mult": 3}))
    elif suite == "unseen":
        for r in range(10):
            for wl in UNSEEN:
                for a in MAIN_ALGS:
                    jobs.append((suite, wl, a, r, {}))
    elif suite == "legacy":
        for r in range(15):
            for a in ("PSO", "GWO", "WOA", "GA", "RS"):
                jobs.append((suite, "medium", a, r, {}))
    # longest jobs first for better load balancing
    order = {"xlarge": 0, "large": 1, "medium": 2, "small": 3}
    jobs.sort(key=lambda j: (order[j[1].split("_")[0]], j[3]))
    return jobs


def run_heuristics():
    """Evaluate the deterministic list schedulers once per workload and write the CSV."""
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "heuristic_runs.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for wl in WORKLOADS:
            env = get_env(wl)
            for name, fn in HEURISTICS.items():
                if name == "DL-MCT":
                    continue                    # not part of the reported comparison
                t0 = time.perf_counter()
                x = fn(env)
                rt = time.perf_counter() - t0
                d = env.metrics(x)
                w.writerow(dict(suite="heuristic", workload=wl, algorithm=name, run=0, seed=0,
                                fitness=d["fitness"], makespan=d["makespan"], resource_utilization=d["util"],
                                deadline_satisfaction=d["dsat"], sla_violation_rate=d["viol"],
                                throughput=d["throughput"], load_balance=d["load_balance"],
                                cost=d["cost"], runtime_s=rt, nfe=1))
    print("heuristics ->", path)


def run_suite(suite, workers=2):
    """Run all not-yet-completed jobs of ``suite`` in parallel, appending results incrementally.

    Completed (workload, algorithm, run) triples found in an existing CSV file
    are skipped, which makes the experiment resumable.

    Parameters
    ----------
    suite : str
        Name of the suite (see module docstring).
    workers : int, default 2
        Number of worker processes.
    """
    os.makedirs(RESULTS, exist_ok=True)
    csv_path = os.path.join(RESULTS, f"{suite}_runs.csv")
    tr_path = os.path.join(RESULTS, f"{suite}_traces.jsonl")
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as fh:
            for row in csv.DictReader(fh):
                done.add((row["workload"], row["algorithm"], int(row["run"])))
    jobs = [j for j in build_jobs(suite) if (j[1], j[2], j[3]) not in done]
    print(f"[{suite}] {len(jobs)} jobs to run ({len(done)} already done)", flush=True)
    new_file = not os.path.exists(csv_path)
    t0 = time.time()
    with open(csv_path, "a", newline="") as fh, open(tr_path, "a") as ft, Pool(workers) as pool:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            w.writeheader()
        for k, (row, trace) in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            w.writerow(row); fh.flush()
            ft.write(json.dumps({"workload": row["workload"], "algorithm": row["algorithm"],
                                 "run": row["run"], "trace": trace}) + "\n"); ft.flush()
            if k % 20 == 0 or k == len(jobs):
                print(f"[{suite}] {k}/{len(jobs)}  elapsed {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    suites = sys.argv[1:] or ["heuristic", "main", "ablation", "seeded", "extended", "legacy", "unseen"]
    for s in suites:
        if s == "heuristic":
            run_heuristics()
        else:
            run_suite(s)
