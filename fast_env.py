"""
Fast, budget-aware evaluation layer for the cloud task-scheduling problem
=========================================================================

* ``FastCloudEnv`` reproduces ``CloudEnvironment.fitness`` / ``evaluate`` from
  ``cloud_env.py`` exactly (verified in ``verify_fast_env``) but is fully
  vectorised with NumPy, including a batched evaluator for whole populations.
* ``BudgetedProblem`` wraps the evaluator, counts objective-function calls
  (NFE), stops the optimiser with ``BudgetExhausted`` once the budget is used,
  tracks the best-so-far solution and records a convergence trace on a fixed
  NFE grid.  Every algorithm in the study is run through this wrapper, so all
  comparisons are made at an identical number of function evaluations.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations

import time
import numpy as np
from typing import List, Optional

from cloud_env import CloudEnvironment, SchedulingResult, Task, VM

# Weights of the scalarised objective of the original MNO formulation
# (identical to the constants used in ``CloudEnvironment.fitness``).
W_MAKESPAN, W_COST, W_SLA, W_BAL = 0.5, 0.2, 0.2, 0.1
SLA_SCALE, BAL_SCALE = 100.0, 50.0


class BudgetExhausted(Exception):
    """Raised by BudgetedProblem when the NFE budget has been consumed."""


class FastCloudEnv:
    """Vectorised twin of ``CloudEnvironment`` (identical objective).

    The class pre-computes the Expected-Time-to-Compute (ETC) matrix and
    evaluates a whole population of assignments in a single batch.

    Attributes
    ----------
    N, M : int
        Number of tasks and VMs.
    ETC : np.ndarray, shape (N, M)
        ``ETC[i, j] = length_i / mips_j + data_size_i / bw_j``.
    deadline : np.ndarray, shape (N,)
        Task deadlines (non-positive = no deadline).
    has_dl : np.ndarray of bool, shape (N,)
        Mask of deadline-bearing tasks.
    n_dl : int
        Number of deadline-bearing tasks.
    price : np.ndarray, shape (M,)
        Per-VM cost rate.
    """

    def __init__(self, tasks: List[Task], vms: List[VM]):
        self.tasks, self.vms = tasks, vms
        self.N, self.M = len(tasks), len(vms)
        L = np.array([t.length for t in tasks])
        D = np.array([t.data_size for t in tasks])
        mips = np.array([v.mips for v in vms])
        bw = np.array([v.bw for v in vms])
        # Expected-Time-to-Compute matrix  E[i, j] = L_i / mips_j + d_i / bw_j
        self.ETC = L[:, None] / mips[None, :] + np.where(bw > 0, D[:, None] / bw[None, :], 0.0)
        self.deadline = np.array([t.deadline for t in tasks])
        self.has_dl = self.deadline > 0
        self.n_dl = int(self.has_dl.sum())
        self.price = np.array([v.cost_per_sec for v in vms])
        self._rows = np.arange(self.N)

    # ------------------------------------------------------------------ core
    def detailed(self, X: np.ndarray):
        """Batched evaluation of a population of assignments.

        Parameters
        ----------
        X : np.ndarray, shape (P, N)
            Integer assignment matrix (one candidate schedule per row);
            out-of-range entries are clipped to the valid VM range.

        Returns
        -------
        dict of np.ndarray
            Per-candidate arrays: ``fitness``, ``makespan``, ``util``,
            ``dsat`` (deadline satisfaction), ``viol`` (SLA violation rate),
            ``throughput``, ``load_balance``, ``cost``, as well as the VM
            ``loads`` (P, M) and the per-task ``finish`` times (P, N).
        """
        X = np.clip(np.asarray(X, dtype=np.int64), 0, self.M - 1)
        if X.ndim == 1:
            X = X[None, :]
        P, N, M = X.shape[0], self.N, self.M
        t = self.ETC[self._rows[None, :], X]                      # (P, N) processing times
        key = X + (np.arange(P)[:, None] * M)                      # VM id offset per row
        loads = np.bincount(key.ravel(), weights=t.ravel(), minlength=P * M).reshape(P, M)
        # Per-task finish times: tasks on a VM run in index order (FCFS by id).
        # Sort by (row, VM) keeping task order (stable); a global cumulative sum
        # minus the total of all preceding (row, VM) segments gives the finish time.
        flat_key = key.ravel()
        order = np.argsort(flat_key, kind="stable")
        cs = np.cumsum(t.ravel()[order])
        seg_start = np.cumsum(loads.ravel()) - loads.ravel()
        finish_sorted = cs - seg_start[flat_key[order]]
        finish = np.empty_like(cs)
        finish[order] = finish_sorted
        finish = finish.reshape(P, N)
        makespan = loads.max(axis=1)
        mean_load = loads.mean(axis=1)
        util = np.where(makespan > 0, loads.sum(axis=1) / (makespan * M), 0.0)
        # Deadline satisfaction among deadline-bearing tasks only.
        if self.n_dl > 0:
            met = ((finish <= self.deadline[None, :]) & self.has_dl[None, :]).sum(axis=1)
            dsat = met / self.n_dl
        else:
            dsat = np.ones(P)
        viol = 1.0 - dsat
        thr = np.where(makespan > 0, N / np.maximum(makespan, 1e-300), 0.0)
        # Load balance = 1 - coefficient of variation of the VM loads.
        if M > 1:
            lb = np.where((makespan > 0) & (mean_load > 0),
                          1.0 - loads.std(axis=1) / np.maximum(mean_load, 1e-300), 1.0)
        else:
            lb = np.ones(P)
        cost = loads @ self.price
        norm_cost = np.where(makespan > 0, cost / (makespan + 1e-10), 0.0)
        fit = (W_MAKESPAN * makespan + W_COST * norm_cost + W_SLA * viol * SLA_SCALE
               + W_BAL * (1.0 - lb) * BAL_SCALE)
        return dict(fitness=fit, makespan=makespan, util=util, dsat=dsat, viol=viol,
                    throughput=thr, load_balance=lb, cost=cost, loads=loads, finish=finish)

    def fitness_batch(self, X: np.ndarray) -> np.ndarray:
        """Return the fitness of every row of ``X`` (shape (P, N))."""
        return self.detailed(X)["fitness"]

    def fitness(self, x: np.ndarray) -> float:
        """Return the fitness of a single assignment vector ``x``."""
        return float(self.detailed(np.asarray(x)[None, :])["fitness"][0])

    def metrics(self, x: np.ndarray) -> dict:
        """Return all scheduling metrics of a single assignment as plain floats/arrays."""
        d = self.detailed(np.asarray(x)[None, :])
        return {k: (float(v[0]) if v.ndim == 1 else v[0]) for k, v in d.items()}


class BudgetedProblem:
    """NFE-counting objective with best-so-far tracking and convergence trace.

    Each evaluated candidate consumes exactly one function evaluation.  Once
    the budget ``max_nfe`` is used up, ``BudgetExhausted`` is raised so that
    optimisers terminate at an identical evaluation count.

    Parameters
    ----------
    env : FastCloudEnv
        Vectorised evaluator.
    max_nfe : int
        Total evaluation budget.
    n_trace : int, default 100
        Number of equally spaced NFE checkpoints at which the best-so-far
        fitness is recorded for convergence plots.
    """

    def __init__(self, env: FastCloudEnv, max_nfe: int, n_trace: int = 100):
        self.env = env
        self.N, self.M = env.N, env.M
        self.max_nfe = int(max_nfe)
        self.nfe = 0
        self.best_x: Optional[np.ndarray] = None
        self.best_f = np.inf
        self.trace_grid = np.linspace(0, self.max_nfe, n_trace + 1).astype(int)[1:]
        self.trace = []
        self._next_trace = 0
        self.t0 = time.perf_counter()

    # -- internal ----------------------------------------------------------
    def _record(self, X, f):
        """Update the incumbent solution and the convergence trace."""
        k = int(np.argmin(f))
        if f[k] < self.best_f:
            self.best_f = float(f[k])
            self.best_x = np.array(X[k], dtype=np.int64)
        while self._next_trace < len(self.trace_grid) and self.nfe >= self.trace_grid[self._next_trace]:
            self.trace.append(self.best_f)
            self._next_trace += 1

    # -- public API --------------------------------------------------------
    @property
    def remaining(self) -> int:
        """Number of function evaluations still available."""
        return self.max_nfe - self.nfe

    @property
    def progress(self) -> float:
        """Fraction of the evaluation budget consumed, in [0, 1]."""
        return min(1.0, self.nfe / self.max_nfe)

    def evaluate_batch(self, X: np.ndarray, detailed: bool = False):
        """Evaluate the rows of ``X`` (integer assignments).

        If the batch exceeds the remaining budget, only the affordable prefix
        is evaluated (and recorded) before ``BudgetExhausted`` is raised.

        Parameters
        ----------
        X : np.ndarray, shape (P, N) or (N,)
            Candidate assignments.
        detailed : bool, default False
            If True, return the full metric dictionary of
            ``FastCloudEnv.detailed``; otherwise only the fitness vector.
        """
        X = np.atleast_2d(np.asarray(X, dtype=np.int64))
        if self.remaining <= 0:
            raise BudgetExhausted
        n_ok = min(len(X), self.remaining)
        d = self.env.detailed(X[:n_ok])
        self.nfe += n_ok
        self._record(X[:n_ok], d["fitness"])
        if n_ok < len(X):
            raise BudgetExhausted
        return d if detailed else d["fitness"]

    def __call__(self, x) -> float:
        """Single-solution objective (used by the original MNO implementation)."""
        return float(self.evaluate_batch(np.asarray(x)[None, :])[0])

    def finalize_trace(self):
        """Pad the convergence trace with the final best value and return it as an array."""
        while len(self.trace) < len(self.trace_grid):
            self.trace.append(self.best_f)
        return np.array(self.trace)

    @property
    def elapsed(self) -> float:
        """Wall-clock time (s) since the problem object was created."""
        return time.perf_counter() - self.t0


def verify_fast_env(n_tasks=200, n_vms=20, seed=42, n_samples=200) -> float:
    """Check ``FastCloudEnv`` against the original sequential implementation.

    Random assignments are evaluated with both implementations; the function
    asserts agreement of the main metrics on the first five samples and
    returns the maximum absolute fitness discrepancy over all samples.

    Returns
    -------
    float
        ``max |f_fast - f_reference|`` over ``n_samples`` random schedules.
    """
    from cloud_env import generate_workload
    tasks, vms = generate_workload(n_tasks, n_vms, seed)
    ref, fast = CloudEnvironment(tasks, vms), FastCloudEnv(tasks, vms)
    rng = np.random.default_rng(0)
    X = rng.integers(0, n_vms, size=(n_samples, n_tasks))
    f_fast = fast.fitness_batch(X)
    f_ref = np.array([ref.fitness(x) for x in X])
    d = fast.detailed(X)
    max_err = float(np.max(np.abs(f_fast - f_ref)))
    for k in range(5):
        r: SchedulingResult = ref.evaluate(X[k])
        assert np.isclose(r.makespan, d["makespan"][k])
        assert np.isclose(r.deadline_satisfaction, d["dsat"][k])
        assert np.isclose(r.cost, d["cost"][k])
        assert np.isclose(r.load_balance, d["load_balance"][k])
        assert np.allclose(r.per_task_finish_times, d["finish"][k])
    return max_err
