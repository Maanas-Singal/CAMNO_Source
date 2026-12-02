"""
CAMNO - Chemotropic-Anastomotic Mycelium Network Optimizer
==========================================================

An enhanced re-design of the Mycelium Network Optimization (MNO) algorithm
for heterogeneous cloud task scheduling.  Every original MNO mechanism is
kept but replaced by a stronger, formally specified counterpart:

  MNO mechanism            CAMNO counterpart
  -----------------------  ------------------------------------------------
  random initial spores    (C1) Inoculation: heuristic + random spores
  growth (random branch)   (G1) Physarum translocation (sample conductivity)
                           (G5) Levy spore dispersal
  -                        (G3) Chemotropic tip growth  (critical-VM relief)
  -                        (G4) Deadline chemotaxis     (SLA repair)
  reinforcement (xover)    (G2) Anastomosis: VM-block hyphal fusion
  nutrient diffusion       (C2) Physarum conductivity memory  Phi (N x M)
                           (C4) Adaptive nutrient allocation over operators
  pruning                  (C5) Network contraction (linear population decay)
                           (C6) Sclerotium regeneration of stagnant hyphae

Encoding: x in {0..M-1}^N (task i -> VM x_i).  Each offspring costs exactly
one objective evaluation (NFE).  Operators G3/G4 additionally read the ETC
matrix and the loads / finish times returned by the parent's own evaluation
(grey-box information - no extra objective calls).

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np

from fast_env import BudgetedProblem, BudgetExhausted
from heuristics import mct, min_min, max_min, randomized_mct

# Names of the five growth operators, in the order used for adaptive selection.
OPS = ["translocation", "anastomosis", "chemotropic", "chemotaxis", "spore"]


@dataclass
class CAMNOConfig:
    """Hyper-parameters and component switches of CAMNO.

    The ``use_*`` flags disable individual mechanisms and are used in the
    ablation study.
    """
    K0: int = 30                    # initial network size (hyphae)
    K_min: int = 6                  # final network size after contraction
    seed_frac: float = 0.3          # fraction of inoculated (heuristic) hyphae
    rho: float = 0.10               # Physarum conductivity learning rate
    phi_floor: float = 0.02         # min conductivity (relative to uniform 1/M)
    elite_frac: float = 0.25        # fraction of hyphae reinforcing Phi
    alpha: float = 0.30             # credit-assignment smoothing
    p_min: float = 0.05             # minimum operator probability
    S_max: int = 2                  # stagnation limit before regeneration
    tr_lo: float = 0.01             # translocation fraction range
    tr_hi: float = 0.08
    chemo_moves: float = 2.0        # mean extra moves per chemotropic growth
    chemo_eps: float = 0.25         # randomisation of chemotropic choice (top-k)
    dl_fix: float = 2.0             # mean extra tasks repaired by chemotaxis
    levy_scale: float = 0.02        # Levy jump size (fraction of N)
    regen_lo: float = 0.10          # sclerotium regeneration: re-routed fraction range
    regen_hi: float = 0.30
    regen_heal: int = 3             # chemotropic healing moves after regeneration
    # component switches (ablation)
    use_inoculation: bool = True
    use_physarum: bool = True
    use_anastomosis: bool = True
    use_chemotropism: bool = True
    use_chemotaxis: bool = True
    use_levy: bool = True
    use_adaptive: bool = True
    use_contraction: bool = True
    use_regeneration: bool = True


class CAMNO:
    """Chemotropic-Anastomotic Mycelium Network Optimizer.

    Notation used throughout the implementation:

    * ``N`` / ``M``   -- number of tasks / VMs;
    * ``X``           -- population matrix of shape (K, N), one hypha per row;
    * ``f``           -- fitness of each hypha (lower is better);
    * ``loads``       -- per-VM loads of each hypha, shape (K, M);
    * ``finish``      -- per-task finish times of each hypha, shape (K, N);
    * ``phi``         -- Physarum conductivity memory, shape (N, M), whose rows
      are probability distributions over VMs;
    * ``E``           -- ETC matrix, ``E[i, j]`` = time of task i on VM j.

    Parameters
    ----------
    problem : BudgetedProblem
        NFE-counting objective wrapper (also exposes the ETC matrix).
    config : CAMNOConfig, optional
        Hyper-parameters; defaults to ``CAMNOConfig()``.
    seed : int, default 0
        Seed of the random number generator.
    """

    name = "CAMNO"

    def __init__(self, problem: BudgetedProblem, config: CAMNOConfig | None = None, seed: int = 0):
        self.pb = problem
        self.cfg = config or CAMNOConfig()
        self.rng = np.random.default_rng(seed)
        env = problem.env
        self.E = env.ETC
        self.N, self.M = env.N, env.M
        self.deadline, self.has_dl = env.deadline, env.has_dl
        self.rows = np.arange(self.N)
        # Objective weights used by the chemotactic surrogate (constants of fast_env)
        from fast_env import W_MAKESPAN, W_SLA, SLA_SCALE
        self.w_mk, self.w_sla = W_MAKESPAN, W_SLA * SLA_SCALE
        c = self.cfg
        self.active = [c.use_physarum, c.use_anastomosis, c.use_chemotropism, c.use_chemotaxis, c.use_levy]
        if not any(self.active):
            raise ValueError("at least one growth operator must be active")
        # Operator quality estimates (credit assignment); inactive operators stay at zero.
        self.q = np.array([1.0 if a else 0.0 for a in self.active])
        self.op_hist = []

    # ===================================================== initialisation
    def _inoculate(self):
        """(C1) Build the initial network: heuristic "spores" plus random hyphae.

        The first hyphae are the MCT, Min-Min and Max-Min schedules, completed
        by randomised-MCT schedules up to ``seed_frac * K0`` individuals; the
        remaining hyphae are uniformly random assignments.
        """
        c, K = self.cfg, self.cfg.K0
        X = self.rng.integers(0, self.M, (K, self.N))
        if c.use_inoculation:
            seeds = [mct(self.E), min_min(self.E), max_min(self.E)]
            n_seed = max(len(seeds), int(round(c.seed_frac * K)))
            while len(seeds) < n_seed:
                seeds.append(randomized_mct(self.E, self.rng, eps=0.15))
            X[:n_seed] = np.array(seeds[:n_seed])
        return X

    def _set_population(self, X, d):
        """Store the population together with the metrics of its evaluation."""
        self.X = X
        self.f = d["fitness"].copy()
        self.loads = d["loads"].copy()
        self.finish = d["finish"].copy()
        self.stag = np.zeros(len(X), dtype=int)      # stagnation counters

    # =================================================== Physarum memory
    def _init_phi(self):
        """(C2) Initialise the conductivity memory uniformly, then reinforce it once."""
        self.phi = np.full((self.N, self.M), 1.0 / self.M)
        self._reinforce_phi(rate=0.5)

    def _reinforce_phi(self, rate=None):
        """(C2) Physarum-style update of the conductivity matrix ``phi``.

        The elite hyphae deposit a "flux" on the (task, VM) pairs they use,
        weighted by a logarithmic rank weight (as in CMA-ES recombination),
        and the conductivity relaxes towards this flux with learning rate
        ``rho``.  A floor keeps every VM reachable, and each row is
        renormalised to a probability distribution.
        """
        rho = self.cfg.rho if rate is None else rate
        K = len(self.X)
        mu = max(2, int(math.ceil(self.cfg.elite_frac * K)))
        order = np.argsort(self.f)[:mu]
        w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))          # rank weights
        w /= w.sum()
        flux = np.zeros((self.N, self.M))
        for r, k in enumerate(order):
            flux[self.rows, self.X[k]] += w[r]
        self.phi = (1 - rho) * self.phi + rho * flux                    # dD/dt = |Q| - gamma D
        floor = self.cfg.phi_floor / self.M
        np.maximum(self.phi, floor, out=self.phi)
        self.phi /= self.phi.sum(axis=1, keepdims=True)

    def _sample_phi(self, idx):
        """Draw one VM per task in ``idx`` from the conductivity distribution (inverse-CDF sampling)."""
        cum = np.cumsum(self.phi[idx], axis=1)
        u = self.rng.random(len(idx))[:, None] * cum[:, -1:]
        return np.minimum((cum < u).sum(axis=1), self.M - 1)

    # ========================================================= operators
    def op_translocation(self, k):
        """G1: re-route a fraction of tasks along high-conductivity tubes."""
        x = self.X[k].copy()
        frac = self.rng.uniform(self.cfg.tr_lo, self.cfg.tr_hi)
        n = max(1, int(round(frac * self.N)))
        idx = self.rng.choice(self.N, n, replace=False)
        x[idx] = self._sample_phi(idx)
        return x

    def op_anastomosis(self, k):
        """G2: fuse with a better hypha, inheriting whole VM 'tubes' (task blocks)."""
        x = self.X[k].copy()
        better = np.flatnonzero(self.f < self.f[k])
        if len(better) == 0:                                # best hypha: fuse with a random elite
            better = np.argsort(self.f)[1:max(2, len(self.f) // 4) + 1]
        nut = (self.f.max() - self.f[better]) + 1e-9         # nutrient-weighted partner choice
        q = better[self.rng.choice(len(better), p=nut / nut.sum())]
        xq = self.X[q]
        S = self.rng.random(self.M) < self.rng.uniform(0.2, 0.6)    # VM tubes to inherit
        take = S[xq]                                         # tasks whose partner-VM is inherited
        x[take] = xq[take]
        return x

    def op_chemotropic(self, k, x=None, loads=None, n_moves=None):
        """G3: grow tips away from the critical (bottleneck) VM toward nutrient-rich VMs.

        Repeatedly identifies the VM that determines the makespan and tries to
        move one of its tasks to another VM so that the resulting makespan is
        minimal (with probability ``chemo_eps`` one of the top candidates is
        chosen at random).  If no single move improves the makespan, a
        task swap between the critical and the least-loaded VM is attempted.
        All quantities are updated incrementally from the parent's loads, so
        no additional objective evaluation is required.
        """
        x = self.X[k].copy() if x is None else x
        l = self.loads[k].copy() if loads is None else loads
        E, rng = self.E, self.rng
        n_moves = 1 + rng.poisson(self.cfg.chemo_moves) if n_moves is None else n_moves
        for _ in range(n_moves):
            js = int(np.argmax(l))                           # critical VM
            T = np.flatnonzero(x == js)
            if len(T) == 0:
                break
            # pairwise makespan after moving task i (on js) to VM j
            newmax = np.maximum(l[js] - E[T, js][:, None], l[None, :] + E[T, :])
            newmax[:, js] = np.inf
            flat = newmax.ravel()
            kk = min(3, flat.size - 1)
            if rng.random() < self.cfg.chemo_eps:
                cand = np.argpartition(flat, kk)[:kk + 1]
                pick = int(rng.choice(cand))
            else:
                pick = int(np.argmin(flat))
            ti, j = divmod(pick, self.M)
            if flat[pick] < l[js]:
                i = T[ti]
                x[i] = j
                l[js] -= E[i, js]; l[j] += E[i, j]
            else:                                            # no improving move: try a swap
                jl = int(np.argmin(l))
                Tl = np.flatnonzero(x == jl)
                if len(Tl) == 0:
                    break
                a = l[js] - E[T, js][:, None] + E[Tl, js][None, :]
                b = l[jl] - E[Tl, jl][None, :] + E[T, jl][:, None]
                nm = np.maximum(a, b)
                p = int(np.argmin(nm))
                if nm.ravel()[p] >= l[js]:
                    break
                ia, ib = divmod(p, len(Tl))
                i1, i2 = T[ia], Tl[ib]
                x[i1], x[i2] = jl, js
                l[js] += -E[i1, js] + E[i2, js]
                l[jl] += -E[i2, jl] + E[i1, jl]
        return x

    def op_chemotaxis(self, k):
        """G4: move deadline-violating tasks toward VMs where they meet their deadline.

        For each selected late task, every candidate VM is scored with a
        first-order surrogate of the objective change, i.e. the change of the
        makespan plus the SLA effect (deadlines newly met by the task itself
        and by the tasks queued behind it, minus deadlines newly broken for the
        tasks queued behind it on the target VM).  The best strictly improving
        move is applied.  If no task is late, the operator reduces to G3.
        """
        x = self.X[k].copy()
        l = self.loads[k].copy()
        E, rng = self.E, self.rng
        late = np.flatnonzero(self.has_dl & (self.finish[k] > self.deadline))
        if len(late) == 0:
            return self.op_chemotropic(k, x, l)
        n_fix = min(len(late), 1 + rng.poisson(self.cfg.dl_fix))
        chosen = np.sort(rng.choice(late, n_fix, replace=False))
        t = E[self.rows, x]
        slack = self.deadline - self.finish[k]              # <0  => late
        w_sla = self.w_sla / max(1, int(self.has_dl.sum()))
        for i in chosen:
            a = x[i]
            pre = np.bincount(x[:i], weights=t[:i], minlength=self.M)   # prefix load per VM
            meet = (pre + E[i]) <= self.deadline[i]
            later = np.arange(i + 1, self.N)
            later = later[self.has_dl[later]]
            xl, sl = x[later], slack[later]
            # tasks behind i on its current VM gain E[i,a] of slack
            on_a = xl == a
            benefit = int(np.sum(on_a & (sl < 0) & (sl + E[i, a] >= 0)))
            # tasks behind i on candidate VM j lose E[i,j] of slack
            sat = sl >= 0
            dmg = np.bincount(xl[sat], weights=(sl[sat] < E[i, xl[sat]]).astype(float), minlength=self.M)
            # first-order surrogate of the objective change (nutrient gradient)
            o1, o2, o3 = np.argsort(l)[::-1][:3]
            J = np.arange(self.M)
            rest = np.where((o1 != a) & (o1 != J), l[o1],
                            np.where((o2 != a) & (o2 != J), l[o2], l[o3]))   # max load outside {a, j}
            new_mk = np.maximum(np.maximum(rest, l[a] - E[i, a]), l + E[i])
            d_mk = new_mk - l.max()
            score = self.w_mk * d_mk + w_sla * (dmg - meet - benefit)
            score[a] = np.inf                                # staying put is not a move
            j = int(np.argmin(score))
            if score[j] >= 0:
                continue                                     # no improving move for this task
            x[i] = j
            l[a] -= E[i, a]; l[j] += E[i, j]
            t[i] = E[i, j]
        return x

    def op_spore(self, k):
        """G5: Levy-distributed long-range spore dispersal (heavy-tailed reassignment)."""
        x = self.X[k].copy()
        step = abs(float(self._levy()))
        n = int(min(self.N, max(1, round(self.cfg.levy_scale * self.N * step))))
        idx = self.rng.choice(self.N, n, replace=False)
        x[idx] = self.rng.integers(0, self.M, n)
        return x

    def _levy(self, beta=1.5):
        """Levy-stable step length generated with Mantegna's algorithm."""
        num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
        den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
        s = (num / den) ** (1 / beta)
        return self.rng.normal(0, s) / abs(self.rng.normal()) ** (1 / beta)

    # ================================================== adaptive control
    def _probs(self):
        """(C4) Operator selection probabilities from the current quality estimates.

        Probabilities are proportional to the credit ``q`` with a lower bound
        ``p_min`` for every active operator (probability matching).  With
        adaptation disabled, all active operators are equiprobable.
        """
        act = np.array(self.active, dtype=float)
        if not self.cfg.use_adaptive:
            return act / act.sum()
        n = act.sum()
        q = self.q * act
        p = self.cfg.p_min + (1 - n * self.cfg.p_min) * q / max(q.sum(), 1e-12)
        return p * act / (p * act).sum()

    def _credit(self, ops, f_par, f_child):
        """(C4) Credit assignment: exponential moving average of the relative gain per operator."""
        gain = np.maximum(0.0, (f_par - f_child) / np.maximum(f_par, 1e-12))
        for o in range(len(OPS)):
            m = ops == o
            if m.any():
                r = gain[m].mean()
                # The factor 100 expresses the mean relative gain in percent.
                self.q[o] = (1 - self.cfg.alpha) * self.q[o] + self.cfg.alpha * r * 100

    def _target_size(self):
        """(C5) Network contraction: population size as a linear function of the budget used."""
        c = self.cfg
        if not c.use_contraction:
            return c.K0
        return int(round(c.K0 + (c.K_min - c.K0) * self.pb.progress))

    # ============================================================ main
    def run(self):
        """Execute CAMNO until the evaluation budget is exhausted.

        Returns
        -------
        tuple
            ``(best_assignment, best_fitness)`` as tracked by the budgeted
            problem wrapper.
        """
        GEN = [self.op_translocation, self.op_anastomosis, self.op_chemotropic,
               self.op_chemotaxis, self.op_spore]
        try:
            X0 = self._inoculate()
            self._set_population(X0, self.pb.evaluate_batch(X0, detailed=True))
            self._init_phi()
            while True:
                K = len(self.X)
                p = self._probs()
                ops = self.rng.choice(len(OPS), K, p=p)           # operator assigned to each hypha
                # Stagnant hyphae are regenerated; the incumbent best is never replaced.
                regen = (self.stag > self.cfg.S_max) if self.cfg.use_regeneration else np.zeros(K, bool)
                regen[int(np.argmin(self.f))] = False
                children = np.empty_like(self.X)
                for k in range(K):
                    if regen[k]:
                        children[k] = self._regenerate(k)
                    else:
                        children[k] = GEN[ops[k]](k)
                # One batched evaluation: each child costs exactly one NFE.
                d = self.pb.evaluate_batch(children, detailed=True)
                fc = d["fitness"]
                self._credit(ops[~regen], self.f[~regen], fc[~regen])
                self.op_hist.append(p)
                # Greedy (elitist) replacement; regenerated hyphae are always accepted.
                acc = (fc <= self.f) | regen
                improved = fc < self.f
                self.X[acc] = children[acc]
                self.f[acc] = fc[acc]
                self.loads[acc] = d["loads"][acc]
                self.finish[acc] = d["finish"][acc]
                self.stag = np.where(improved | regen, 0, self.stag + 1)
                if self.cfg.use_physarum:
                    self._reinforce_phi()
                # network contraction: prune the weakest hyphae
                K_t = self._target_size()
                if K_t < len(self.X):
                    keep = np.argsort(self.f)[:K_t]
                    self.X, self.f = self.X[keep], self.f[keep]
                    self.loads, self.finish, self.stag = self.loads[keep], self.finish[keep], self.stag[keep]
        except BudgetExhausted:
            pass
        return self.pb.best_x, self.pb.best_f

    def _regenerate(self, k):
        """(C6) Sclerotium germination: a fresh hypha grown from the conductivity field
        around the current best, then healed by chemotropic growth."""
        b = int(np.argmin(self.f))
        x = self.X[b].copy()
        n = max(1, int(round(self.rng.uniform(self.cfg.regen_lo, self.cfg.regen_hi) * self.N)))
        idx = self.rng.choice(self.N, n, replace=False)
        if self.cfg.use_physarum:
            x[idx] = self._sample_phi(idx)
        else:
            x[idx] = self.rng.integers(0, self.M, n)
        if self.cfg.use_chemotropism and self.cfg.regen_heal > 0:
            l = np.bincount(x, weights=self.E[self.rows, x], minlength=self.M)
            x = self.op_chemotropic(k, x, l, n_moves=self.cfg.regen_heal)
        return x
