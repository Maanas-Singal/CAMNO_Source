"""
Constructive list-scheduling heuristics (ETC model)
===================================================

Deterministic and randomised constructive heuristics for independent-task
scheduling on heterogeneous machines.  All heuristics operate on the
Expected-Time-to-Compute (ETC) matrix ``ETC[i, j]``, i.e. the time needed to
process task ``i`` on virtual machine (VM) ``j``, and return an assignment
vector ``x`` with ``x[i] = j``.

The heuristics serve two purposes in the study:

  (i)  as deterministic reference schedulers in the comparison, and
  (ii) as the "inoculum" that seeds part of the initial CAMNO population.

None of them calls the objective function, so they consume zero function
evaluations (NFE).

References
----------
* O. H. Ibarra and C. E. Kim, "Heuristic algorithms for scheduling
  independent tasks on nonidentical processors", J. ACM 24(2), 1977.
* T. D. Braun et al., "A comparison of eleven static heuristics for mapping
  a class of independent tasks onto heterogeneous distributed computing
  systems", J. Parallel Distrib. Comput. 61(6), 2001.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations
import numpy as np


def mct(ETC: np.ndarray, order=None) -> np.ndarray:
    """Minimum Completion Time (MCT) list scheduling.

    Tasks are taken in ``order`` (default: index order, which is also the
    FCFS execution order on every VM) and each is placed on the VM on which
    it would finish earliest given the load accumulated so far.

    Parameters
    ----------
    ETC : np.ndarray, shape (N, M)
        Expected-time-to-compute matrix for N tasks and M VMs.
    order : array-like of int, optional
        Order in which the tasks are considered.

    Returns
    -------
    np.ndarray, shape (N,)
        Task-to-VM assignment vector.
    """
    N, M = ETC.shape
    order = np.arange(N) if order is None else order
    load = np.zeros(M)                       # accumulated busy time of each VM
    x = np.empty(N, dtype=np.int64)
    for i in order:
        # Completion time of task i on VM j is load[j] + ETC[i, j].
        j = int(np.argmin(load + ETC[i]))
        x[i] = j
        load[j] += ETC[i, j]
    return x


def min_min(ETC: np.ndarray) -> np.ndarray:
    """Classic Min-Min heuristic (Ibarra & Kim 1977; Braun et al. 2001).

    At every step, the unassigned task whose *minimum* completion time over all
    VMs is smallest is committed to the VM that attains this minimum.

    Parameters
    ----------
    ETC : np.ndarray, shape (N, M)
        Expected-time-to-compute matrix.

    Returns
    -------
    np.ndarray, shape (N,)
        Task-to-VM assignment vector.
    """
    N, M = ETC.shape
    load = np.zeros(M)
    x = np.empty(N, dtype=np.int64)
    unassigned = np.ones(N, dtype=bool)
    idx = np.arange(N)
    for _ in range(N):
        cand = idx[unassigned]
        ct = load[None, :] + ETC[cand]                    # completion times
        best_vm = ct.argmin(axis=1)                       # best VM for each candidate
        best_ct = ct[np.arange(len(cand)), best_vm]       # its completion time
        k = int(best_ct.argmin())                         # task with the smallest such time
        i, j = cand[k], best_vm[k]
        x[i] = j
        load[j] += ETC[i, j]
        unassigned[i] = False
    return x


def max_min(ETC: np.ndarray) -> np.ndarray:
    """Classic Max-Min heuristic.

    Identical to Min-Min except that the unassigned task with the *largest*
    minimum completion time is scheduled first, which tends to place long tasks
    early and to balance the load more evenly.

    Parameters
    ----------
    ETC : np.ndarray, shape (N, M)
        Expected-time-to-compute matrix.

    Returns
    -------
    np.ndarray, shape (N,)
        Task-to-VM assignment vector.
    """
    N, M = ETC.shape
    load = np.zeros(M)
    x = np.empty(N, dtype=np.int64)
    unassigned = np.ones(N, dtype=bool)
    idx = np.arange(N)
    for _ in range(N):
        cand = idx[unassigned]
        ct = load[None, :] + ETC[cand]
        best_vm = ct.argmin(axis=1)
        best_ct = ct[np.arange(len(cand)), best_vm]
        k = int(best_ct.argmax())                         # largest minimum completion time
        i, j = cand[k], best_vm[k]
        x[i] = j
        load[j] += ETC[i, j]
        unassigned[i] = False
    return x


def deadline_mct(ETC: np.ndarray, deadline: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Deadline-aware MCT (index / FCFS order).

    Among the VMs on which task ``i`` would meet its deadline, choose the one
    with the smallest resulting load (ties are broken in favour of the cheaper
    VM); if no VM meets the deadline, fall back to plain minimum completion
    time.  Tasks without a deadline (``deadline <= 0``) are handled by MCT.

    Parameters
    ----------
    ETC : np.ndarray, shape (N, M)
        Expected-time-to-compute matrix.
    deadline : np.ndarray, shape (N,)
        Per-task deadlines; non-positive values denote "no deadline".
    price : np.ndarray, shape (M,)
        Per-VM cost rate, used only as a tie-breaker.

    Returns
    -------
    np.ndarray, shape (N,)
        Task-to-VM assignment vector.
    """
    N, M = ETC.shape
    load = np.zeros(M)
    x = np.empty(N, dtype=np.int64)
    for i in range(N):
        ct = load + ETC[i]
        if deadline[i] > 0:
            ok = ct <= deadline[i]                        # VMs that satisfy the deadline
            if ok.any():
                # The small price term acts as a lexicographic tie-breaker.
                score = np.where(ok, ct + 1e-6 * price, np.inf)
                j = int(np.argmin(score))
            else:
                j = int(np.argmin(ct))
        else:
            j = int(np.argmin(ct))
        x[i] = j
        load[j] += ETC[i, j]
    return x


def randomized_mct(ETC: np.ndarray, rng: np.random.Generator, eps: float = 0.1) -> np.ndarray:
    """Randomised MCT: random task order and epsilon-greedy VM choice (top-3).

    With probability ``eps`` a task is placed on a VM drawn uniformly from the
    three VMs with the smallest completion times; otherwise the greedy MCT
    choice is taken.  The randomisation produces diverse, high-quality seeds.

    Parameters
    ----------
    ETC : np.ndarray, shape (N, M)
        Expected-time-to-compute matrix.
    rng : np.random.Generator
        Source of randomness.
    eps : float, default 0.1
        Probability of the randomised (non-greedy) choice.

    Returns
    -------
    np.ndarray, shape (N,)
        Task-to-VM assignment vector.
    """
    N, M = ETC.shape
    order = rng.permutation(N)
    load = np.zeros(M)
    x = np.empty(N, dtype=np.int64)
    for i in order:
        ct = load + ETC[i]
        if rng.random() < eps:
            # argpartition returns the indices of the three smallest values.
            top = np.argpartition(ct, min(2, M - 1))[:3]
            j = int(rng.choice(top))
        else:
            j = int(np.argmin(ct))
        x[i] = j
        load[j] += ETC[i, j]
    return x


# Registry of deterministic heuristics; each entry maps an environment object
# (exposing ``ETC``, ``deadline`` and ``price``) to an assignment vector.
HEURISTICS = {
    "MCT": lambda env: mct(env.ETC),
    "Min-Min": lambda env: min_min(env.ETC),
    "Max-Min": lambda env: max_min(env.ETC),
    "DL-MCT": lambda env: deadline_mct(env.ETC, env.deadline, env.price),
}
