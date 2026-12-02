"""
Recent (2023-2025) metaheuristics used as comparison baselines
==============================================================

All eight algorithms are implemented from their original update equations
and cross-checked against the reference implementations in MEALPY
(github.com/thieu1995/mealpy).  They are continuous optimisers, so the
standard random-key -> VM decoding used in the cloud-scheduling literature
is applied:

    z in [0, M)^N   ->   x_i = min(floor(z_i), M - 1)

All population updates are evaluated in synchronous batches (the "parallel"
mode of the reference implementations).  Iteration schedules that depend on
t / T use tau = NFE / NFE_max, so every algorithm uses the same budget.

  RIME   Su et al., Neurocomputing 532 (2023) 183-214
  COA    Jia et al., Artificial Intelligence Review 56 (2023) 1919-1979   (Crayfish)
  HO     Amiri et al., Scientific Reports 14 (2024) 5032                  (Hippopotamus)
  SBOA   Fu et al., Artificial Intelligence Review 57 (2024) 123          (Secretary bird)
  EEFO   Zhao et al., Expert Systems with Applications 238 (2024) 122200  (Electric eel)
  APO    Wang et al., Knowledge-Based Systems 295 (2024) 111737           (Artificial protozoa)
  SFOA   Zhong et al., Neural Computing and Applications 37 (2025) 3641   (Starfish)
  MSO    He et al., Advances in Engineering Software 203 (2025) 103883    (Mirage search)

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

from __future__ import annotations

import math
import numpy as np
from fast_env import BudgetedProblem, BudgetExhausted

EPS = 1e-12                      # numerical guard against division by zero


def levy(rng: np.random.Generator, size, beta: float = 1.5, multiplier: float = 1.0):
    """Draw Levy-stable steps with Mantegna's algorithm.

    Parameters
    ----------
    rng : np.random.Generator
        Source of randomness.
    size : int or tuple of int
        Shape of the sample.
    beta : float, default 1.5
        Stability (tail) index of the Levy distribution, ``0 < beta <= 2``.
    multiplier : float, default 1.0
        Global scale applied to the steps.
    """
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (num / den) ** (1 / beta)
    u = rng.normal(0, sigma, size)
    v = rng.normal(0, 1, size)
    return multiplier * u / np.abs(v) ** (1 / beta)


class ContinuousScheduler:
    """Base class: random-key encoding, batch evaluation, greedy selection.

    A candidate is a real vector ``z`` in ``[0, M)^D`` (``D`` = number of tasks,
    ``M`` = number of VMs) that is decoded to a discrete assignment by flooring.
    Subclasses implement one iteration of the respective algorithm in ``step``.

    Parameters
    ----------
    problem : BudgetedProblem
        NFE-counting objective wrapper.
    pop_size : int, default 30
        Population size.
    seed : int, default 0
        Seed of the random number generator.
    init_assignments : np.ndarray, optional
        Integer assignments (e.g. heuristic schedules) used to seed the first
        individuals of the initial population.
    """

    name = "base"
    nfe_per_iter = 1.0          # in units of pop_size (used to estimate T)

    def __init__(self, problem: BudgetedProblem, pop_size: int = 30, seed: int = 0,
                 init_assignments: np.ndarray | None = None):
        self.pb = problem
        self.D, self.M = problem.N, problem.M
        self.P = pop_size
        self.rng = np.random.default_rng(seed)
        self.lb = np.zeros(self.D)                       # lower bound of every dimension
        self.ub = np.full(self.D, self.M - 1e-9)         # upper bound (exclusive of M)
        self.init_assignments = init_assignments
        # Estimated number of iterations T within the evaluation budget.
        self.T = max(2, int(problem.max_nfe / (self.nfe_per_iter * pop_size)))

    # ---- encoding ---------------------------------------------------------
    def decode(self, Z):
        """Random-key decoding: ``x_i = min(floor(z_i), M - 1)``."""
        return np.minimum(np.floor(Z).astype(np.int64), self.M - 1)

    def clip(self, Z):
        """Project candidates onto the box ``[lb, ub]``."""
        return np.clip(Z, self.lb, self.ub)

    def evaluate(self, Z):
        """Clip, decode and evaluate a batch of candidates (consumes NFE)."""
        return self.pb.evaluate_batch(self.decode(self.clip(Z)))

    def init_population(self):
        """Sample the initial population uniformly (optionally seeded) and evaluate it."""
        Z = self.lb + self.rng.random((self.P, self.D)) * (self.ub - self.lb)
        if self.init_assignments is not None:            # optional heuristic seeding
            k = min(len(self.init_assignments), self.P)
            Z[:k] = self.init_assignments[:k] + self.rng.random((k, self.D)) * 0.999
        self.Z = Z
        self.F = self.evaluate(self.Z)
        self._update_best()

    def _update_best(self):
        """Update the global best-so-far solution ``gbest`` / ``gbest_f``."""
        k = int(np.argmin(self.F))
        if not hasattr(self, "gbest_f") or self.F[k] < self.gbest_f:
            self.gbest_f = float(self.F[k])
            self.gbest = self.Z[k].copy()

    def greedy(self, idx, Znew, Fnew):
        """Greedy selection: individuals ``idx`` are replaced where the new candidate is better."""
        better = Fnew < self.F[idx]
        sel = np.asarray(idx)[better]
        self.Z[sel] = Znew[better]
        self.F[sel] = Fnew[better]
        self._update_best()

    @property
    def tau(self):
        """Fraction of the evaluation budget consumed (drives iteration schedules)."""
        return self.pb.progress

    def step(self, t: int):
        """Perform one iteration ``t`` of the algorithm (implemented by subclasses)."""
        raise NotImplementedError

    def run(self):
        """Run until the evaluation budget is exhausted; return ``(best_x, best_f)``."""
        try:
            self.init_population()
            t = 1
            while True:
                self.step(t)
                t += 1
        except BudgetExhausted:
            pass
        return self.pb.best_x, self.pb.best_f


# =========================================================================
# 1. RIME (2023) - soft-rime search, hard-rime puncture, positive greedy
# =========================================================================
class RIME(ContinuousScheduler):
    """RIME optimisation algorithm (Su et al., Neurocomputing 2023).

    Soft-rime search moves candidates around the best solution with a
    time-varying "rime factor"; hard-rime puncture copies dimensions of the best
    solution into candidates with a probability given by their normalised
    fitness.  Selection is greedy.
    """

    name = "RIME"

    def __init__(self, *a, w: float = 5.0, **k):
        super().__init__(*a, **k)
        self.w = w                                      # step-count parameter of the rime factor

    def step(self, t):
        tau = self.tau
        r = self.rng.random()
        rime_factor = (r - 0.5) * 2 * math.cos(math.pi * tau * 10) * (1 - round(tau * self.w) / self.w)
        E = math.sqrt(max(tau, 1e-12))                   # coefficient of environment
        fn = self.F / (np.linalg.norm(self.F) + EPS)                 # normalised fitness
        Zn = self.Z.copy()
        # Soft-rime search
        soft = self.rng.random((self.P, self.D)) < E
        cand = self.gbest[None, :] + rime_factor * (self.lb + self.rng.random((self.P, self.D)) * (self.ub - self.lb))
        Zn[soft] = cand[soft]
        # Hard-rime puncture
        hard = self.rng.random((self.P, self.D)) < fn[:, None]
        Zn[hard] = np.broadcast_to(self.gbest, Zn.shape)[hard]
        Zn = self.clip(Zn)
        self.greedy(np.arange(self.P), Zn, self.evaluate(Zn))


# =========================================================================
# 2. Crayfish Optimization Algorithm (2023)
# =========================================================================
class COA(ContinuousScheduler):
    """Crayfish Optimization Algorithm (Jia et al., Artificial Intelligence Review 2023).

    The ambient temperature selects the behaviour: above 30 degrees the
    crayfish seek a shelter ("summer resort") or compete for it; otherwise
    they forage, with the food size controlling the foraging mode.
    """

    name = "COA"

    @staticmethod
    def p_obj(temp, c1=0.2, sigma=3.0, mu=25.0):
        """Gaussian food-intake probability as a function of the temperature."""
        return c1 * (1 / (math.sqrt(2 * math.pi) * sigma)) * math.exp(-(temp - mu) ** 2 / (2 * sigma ** 2))

    def step(self, t):
        C = 2.0 - self.tau                               # decreasing control coefficient
        temp = self.rng.random() * 15 + 20               # temperature in [20, 35]
        cur_best = self.Z[int(np.argmin(self.F))]
        xf = (self.gbest + cur_best) / 2.0               # shelter position
        Xfood = self.gbest.copy()
        Zn = np.empty_like(self.Z)
        p = self.p_obj(temp)
        for i in range(self.P):
            x = self.Z[i]
            if temp > 30:
                if self.rng.random() < 0.5:                         # summer resort
                    Zn[i] = x + C * self.rng.random(self.D) * (xf - x)
                else:                                               # competition
                    z = self.rng.integers(0, self.P, self.D)
                    Zn[i] = x - self.Z[z, np.arange(self.D)] + xf
            else:                                                   # foraging
                Q = 3 * self.rng.random() * self.F[i] / (self.gbest_f + EPS)   # food size
                if Q > 2:
                    Xfood = math.exp(-1 / Q) * Xfood
                    Zn[i] = x + Xfood * p * (np.cos(2 * np.pi * self.rng.random(self.D))
                                             - np.sin(2 * np.pi * self.rng.random(self.D)))
                else:
                    Zn[i] = (x - Xfood + self.rng.random(self.D) * x) * p
        Zn = self.clip(Zn)
        self.greedy(np.arange(self.P), Zn, self.evaluate(Zn))


# =========================================================================
# 3. Hippopotamus Optimization (2024)
# =========================================================================
class HO(ContinuousScheduler):
    """Hippopotamus Optimization algorithm (Amiri et al., Scientific Reports 2024).

    Each iteration has three phases: position update in the river or pond
    (exploration), defence against predators (exploration) and escape from
    the predator (exploitation).  The population is split into two halves
    (hence the population size is made even): phase 1 evaluates a male and a
    female candidate for the first half, phase 2 one candidate for the second
    half and phase 3 one candidate for every individual.  This amounts to
    roughly three evaluations per individual and iteration, which is the value
    ``nfe_per_iter`` uses to estimate the iteration horizon ``T``.
    """

    name = "HO"
    nfe_per_iter = 3.0

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        if self.P % 2:
            self.P += 1

    def _h(self, i1, i2):
        """Return the five candidate coefficient vectors h_1, ..., h_5 of phase 1."""
        r1, r2 = self.rng.integers(0, 2, 2)
        D = self.D
        return [i2 * self.rng.random(D) + (1 - r1), 2.0 * self.rng.random(D) - 1.0,
                self.rng.random(D), i1 * self.rng.random(D) + (1 - r2),
                np.full(D, self.rng.random())]

    def step(self, t):
        half = self.P // 2
        dom = self.gbest.copy()                          # dominant hippopotamus
        # ---- Phase 1: position update in river/pond (exploration) --------
        idx = np.arange(half)
        male = np.empty((half, self.D)); female = np.empty((half, self.D))
        T_ = math.exp(-t / self.T)                                  # "temperature" exp(-t/T)
        for a, i in enumerate(idx):
            cur = self.Z[i]
            i1, i2 = self.rng.integers(1, 3, 2)
            gsz = self.rng.integers(1, self.P + 1)
            MG = self.Z[self.rng.choice(self.P, gsz, replace=False)].mean(axis=0)
            h = self._h(i1, i2)
            h1, h2 = h[self.rng.integers(0, 5)], h[self.rng.integers(0, 5)]
            male[a] = cur + self.rng.random() * (dom - i1 * cur)
            if T_ > 0.6:
                female[a] = cur + h1 * (dom - i2 * MG)
            elif self.rng.random() > 0.5:
                female[a] = cur + h2 * (MG - dom)
            else:
                female[a] = self.lb + self.rng.random() * (self.ub - self.lb)
        male = self.clip(male); female = self.clip(female)
        self.greedy(idx, male, self.evaluate(male))
        self.greedy(idx, female, self.evaluate(female))
        # ---- Phase 2: defence against predators (exploration) ------------
        idx2 = np.arange(half, self.P)
        pred = self.lb + self.rng.random((len(idx2), self.D)) * (self.ub - self.lb)
        Fpred = self.evaluate(pred)
        new = np.empty_like(pred)
        for a, i in enumerate(idx2):
            dist = np.abs(pred[a] - self.Z[i])
            f_, c_, d_, g_ = (self.rng.uniform(2, 4), self.rng.uniform(1, 1.5),
                              self.rng.uniform(2, 3), self.rng.uniform(-1, 1))
            RL = levy(self.rng, self.D, 1.5, 0.05)
            coef = f_ / (c_ - d_ * math.cos(2 * math.pi * g_))
            if Fpred[a] < self.F[i]:
                fac = np.where(dist == 0, EPS, dist)
            else:
                fac = 2.0 * dist + self.rng.random(self.D)
            new[a] = RL * pred[a] + coef * (1.0 / fac)
        new = self.clip(new)
        self.greedy(idx2, new, self.evaluate(new))
        # ---- Phase 3: escaping from the predator (exploitation) ----------
        llb, lub = self.lb / t, self.ub / t              # shrinking local bounds
        new = np.empty_like(self.Z)
        for i in range(self.P):
            sc = self.rng.integers(0, 3)
            s1 = (2 * self.rng.random(self.D) - 1) if sc == 0 else (self.rng.normal() if sc == 1 else self.rng.random())
            new[i] = self.Z[i] + self.rng.random() * (llb + s1 * (lub - llb))
        new = self.clip(new)
        self.greedy(np.arange(self.P), new, self.evaluate(new))


# =========================================================================
# 4. Secretary Bird Optimization Algorithm (2024)
# =========================================================================
class SBOA(ContinuousScheduler):
    """Secretary Bird Optimization Algorithm (Fu et al., Artificial Intelligence Review 2024).

    The hunting strategy (exploration) is split into three stages according
    to the budget used; the escape strategy (exploitation) either moves the
    candidates around the best solution or relative to a random peer.
    """

    name = "SBOA"
    nfe_per_iter = 2.0

    def step(self, t):
        tau = self.tau
        CF = (1.0 - tau) ** (2.0 * tau)                  # convergence factor
        P, D = self.P, self.D
        # ---- Hunting strategy (exploration) ------------------------------
        if tau < 1 / 3:                                  # searching for prey
            r1 = self.rng.integers(0, P, P); r2 = self.rng.integers(0, P, P)
            Zn = self.Z + (self.Z[r1] - self.Z[r2]) * self.rng.random((P, D))
        elif tau < 2 / 3:                                # consuming prey
            RB = self.rng.normal(0, 1, (P, D))
            Zn = self.gbest + math.exp(tau ** 4) * (RB - 0.5) * (self.gbest - self.Z)
        else:                                            # attacking prey
            RL = levy(self.rng, (P, D), 1.5, 0.5)
            Zn = self.gbest + CF * self.Z * RL
        Zn = self.clip(Zn)
        self.greedy(np.arange(P), Zn, self.evaluate(Zn))
        # ---- Escape strategy (exploitation) ------------------------------
        r = self.rng.random()
        xr = self.Z[self.rng.integers(0, P)].copy()
        if r < 0.5:
            RB = self.rng.random((P, D))
            Zn = self.gbest + (1 - tau) ** 2 * (2 * RB - 1) * self.Z
        else:
            K = np.round(1 + self.rng.random((P, 1)))
            Zn = self.Z + self.rng.random((P, D)) * (xr - K * self.Z)
        Zn = self.clip(Zn)
        self.greedy(np.arange(P), Zn, self.evaluate(Zn))


# =========================================================================
# 5. Electric Eel Foraging Optimization (2024)
# =========================================================================
class EEFO(ContinuousScheduler):
    """Electric Eel Foraging Optimization (Zhao et al., Expert Systems with Applications 2024).

    An energy factor decides between interaction (exploration) and the
    resting, migrating and hunting behaviours (exploitation).  Out-of-bound
    dimensions are re-sampled uniformly instead of being clipped.
    """

    name = "EEFO"

    def clip(self, Z):                       # EEFO re-samples out-of-bound dimensions
        bad = (Z < self.lb) | (Z > self.ub)
        if bad.any():
            Z = np.where(bad, self.lb + self.rng.random(Z.shape) * (self.ub - self.lb), Z)
        return Z

    def step(self, t):
        tau = self.tau
        P, D = self.P, self.D
        mean = self.Z.mean(axis=0)                       # population centroid
        e0 = 4 * math.sin(1 - tau)                       # initial energy factor
        Zn = np.empty_like(self.Z)
        g = self.gbest
        for i in range(P):
            x = self.Z[i]
            E = e0 * math.log(1 / max(self.rng.random(), 1e-300))   # energy of the eel
            dv = np.zeros(D)                             # random subset of active dimensions
            n_dim = int(math.ceil((1 - tau) * self.rng.random() * (D - 2) + 2))
            dv[self.rng.choice(D, min(n_dim, D), replace=False)] = 1
            if E > 1:                                              # interaction
                j = self.rng.integers(0, P - 1); j = j + (j >= i)
                if self.F[j] < self.F[i]:
                    if self.rng.random() > 0.5:
                        Zn[i] = self.Z[j] + self.rng.standard_normal() * dv * (mean - x)
                    else:
                        xr = self.lb + self.rng.random(D) * (self.ub - self.lb)
                        Zn[i] = self.Z[j] + self.rng.standard_normal() * dv * (xr - x)
                else:
                    if self.rng.random() > 0.5:
                        Zn[i] = x + self.rng.standard_normal() * dv * (mean - self.Z[j])
                    else:
                        xr = self.lb + self.rng.random(D) * (self.ub - self.lb)
                        Zn[i] = x + self.rng.standard_normal() * dv * (xr - self.Z[j])
            else:
                rp = self.rng.random()
                if rp < 1 / 3:                                         # resting
                    alpha = 2 * (math.e - math.exp(tau)) * math.sin(2 * math.pi * self.rng.random())
                    rn, rd = self.rng.integers(0, P), self.rng.integers(0, D)
                    zs = (self.Z[rn, rd] - self.lb[rd]) / (self.ub[rd] - self.lb[rd])
                    zv = self.lb + zs * (self.ub - self.lb)
                    ri = zv + alpha * np.abs(zv - g)
                    Zn[i] = ri + self.rng.standard_normal() * (ri - round(self.rng.random()) * x)
                elif rp > 2 / 3:                                       # migration
                    rn, rd = self.rng.integers(0, P), self.rng.integers(0, D)
                    zs = (self.Z[rn, rd] - self.lb[rd]) / (self.ub[rd] - self.lb[rd])
                    zv = self.lb + zs * (self.ub - self.lb)
                    alpha = 2 * (math.e - math.exp(tau)) * math.sin(2 * math.pi * self.rng.random())
                    ri = zv + alpha * np.abs(zv - g)
                    beta = 2 * (math.e - math.exp(tau)) * math.sin(2 * math.pi * self.rng.random())
                    hr = g + beta * np.abs(mean - g)
                    L = levy(self.rng, D, 1.5, 0.01)
                    Zn[i] = -self.rng.random() * ri + self.rng.random() * hr - L * (hr - x)
                else:                                                  # hunting
                    beta = 2 * (math.e - math.exp(tau)) * math.sin(2 * math.pi * self.rng.random())
                    hp = g + beta * np.abs(mean - g)
                    r4 = self.rng.random()
                    eta = math.exp(r4 * (1 - t) / self.T) * math.cos(2 * math.pi * r4)
                    Zn[i] = hp + eta * (hp - round(self.rng.random()) * x)
        Zn = self.clip(Zn)
        self.greedy(np.arange(P), Zn, self.evaluate(Zn))


# =========================================================================
# 6. Artificial Protozoa Optimizer (2024)
# =========================================================================
class APO(ContinuousScheduler):
    """Artificial Protozoa Optimizer (Wang et al., Knowledge-Based Systems 2024).

    Models the foraging (autotrophic / heterotrophic) and dormancy /
    reproduction behaviour of protozoa on a fitness-sorted population.

    Parameters
    ----------
    pf_max : float, default 0.1
        Maximum proportion of the population in dormancy / reproduction.
    n_pairs : int, default 2
        Number of neighbour pairs used to build the foraging direction.
    """

    name = "APO"

    def __init__(self, *a, pf_max: float = 0.1, n_pairs: int = 2, **k):
        super().__init__(*a, **k)
        self.pf_max, self.np_ = pf_max, n_pairs

    def step(self, t):
        tau = self.tau
        P, D = self.P, self.D
        o = np.argsort(self.F); self.Z, self.F = self.Z[o], self.F[o]      # sorted population
        pf = self.pf_max * self.rng.random()             # proportion of fraction
        ri = set(self.rng.choice(P, int(math.ceil(P * pf)), replace=False).tolist())
        Zn = np.empty_like(self.Z)
        for i in range(P):
            x = self.Z[i]
            if i in ri:                                             # dormancy / reproduction
                pdr = 0.5 * (1 + math.cos((1 - (i + 1) / P) * math.pi))   # probability of dormancy
                xr = self.lb + self.rng.random(D) * (self.ub - self.lb)
                if self.rng.random() < pdr:
                    Zn[i] = xr
                else:
                    flag = 1 if self.rng.random() < 0.5 else -1
                    mr = np.zeros(D)
                    mr[self.rng.choice(D, int(math.ceil(self.rng.random() * D)), replace=False)] = 1
                    Zn[i] = x + flag * self.rng.random() * xr * mr
            else:                                                   # foraging
                ff = self.rng.random() * (1 + math.cos(tau * math.pi))
                mf = np.zeros(D)
                mf[self.rng.choice(D, int(math.ceil(D * (i + 1) / P)), replace=False)] = 1
                pah = 0.5 * (1 + math.cos(tau * math.pi))         # autotroph/heterotroph probability
                epn = np.zeros((self.np_, D))
                if self.rng.random() < pah:                         # autotrophic
                    j = self.rng.integers(0, P)
                    for k in range(self.np_):
                        if i == 0:
                            km, kp = i, self.rng.integers(i + 1, P)
                        elif i == P - 1:
                            km, kp = self.rng.integers(0, P - 1), i
                        else:
                            km, kp = self.rng.integers(0, i), self.rng.integers(i + 1, P)
                        wa = math.exp(-abs(self.F[km] / (self.F[kp] + EPS)))
                        epn[k] = wa * (self.Z[km] - self.Z[kp])
                    Zn[i] = x + ff * (self.Z[j] - x + epn.mean(axis=0)) * mf
                else:                                               # heterotrophic
                    for k in range(1, self.np_ + 1):
                        imk, ipk = max(0, i - k), min(P - 1, i + k)
                        wh = math.exp(-abs(self.F[imk] / (self.F[ipk] + EPS)))
                        epn[k - 1] = wh * (self.Z[imk] - self.Z[ipk])
                    flag = 1 if self.rng.random() < 0.5 else -1
                    xnear = (1 + flag * self.rng.random(D) * (1 - tau)) * x
                    Zn[i] = x + ff * (xnear - x + epn.mean(axis=0)) * mf
        Zn = self.clip(Zn)
        self.greedy(np.arange(P), Zn, self.evaluate(Zn))


# =========================================================================
# 7. Starfish Optimization Algorithm (2025)
# =========================================================================
class SFOA(ContinuousScheduler):
    """Starfish Optimization Algorithm (Zhong et al., Neural Computing and Applications 2025).

    With probability ``gp`` the exploration stage (five-arm search pattern)
    is executed, otherwise the exploitation stage (preying and regeneration).

    Parameters
    ----------
    gp : float, default 0.5
        Probability of choosing the exploration stage in an iteration.
    """

    name = "SFOA"

    def __init__(self, *a, gp: float = 0.5, **k):
        super().__init__(*a, **k)
        self.gp = gp

    def step(self, t):
        tau = self.tau
        P, D = self.P, self.D
        theta = math.pi / 2 * tau
        tEO = (1 - tau) * math.cos(theta)
        g = self.gbest
        Zn = self.Z.copy()
        if self.rng.random() < self.gp:                             # exploration (5 arms)
            for i in range(P):
                x = self.Z[i]
                if D > 5:
                    jp = self.rng.choice(D, 5, replace=False)       # five dimensions (arms) to update
                    pm = (2 * self.rng.random(D) - 1) * math.pi
                    p1 = x + pm * (g - x) * math.cos(theta)
                    p2 = x - pm * (g - x) * math.sin(theta)
                    pos = np.where(self.rng.random(D) < self.gp, p1, p2)
                    v = pos[jp]
                    oob = (v < self.lb[jp]) | (v > self.ub[jp])
                    Zn[i, jp] = np.where(oob, x[jp], v)
                else:
                    jp = self.rng.integers(0, D)
                    im = self.rng.choice(P, 2, replace=False)
                    val = tEO * x[jp] + (2 * self.rng.random() - 1) * (self.Z[im[0], jp] - x[jp]) \
                        + (2 * self.rng.random() - 1) * (self.Z[im[1], jp] - x[jp])
                    Zn[i, jp] = val if self.lb[jp] <= val <= self.ub[jp] else x[jp]
        else:                                                       # exploitation (preying)
            df = self.rng.choice(P, 5, replace=False)
            dm = g[None, :] - self.Z[df]                            # distances to the best solution
            for i in range(P):
                kp = self.rng.choice(5, 2, replace=False)
                r1, r2 = self.rng.random(2)
                Zn[i] = self.Z[i] + r1 * dm[kp[0]] + r2 * dm[kp[1]]
            Zn[P - 1] = math.exp(-tau * P) * self.Z[P - 1]               # regeneration
        Zn = self.clip(Zn)
        self.greedy(np.arange(P), Zn, self.evaluate(Zn))


# =========================================================================
# 8. Mirage Search Optimization (2025)
# =========================================================================
# Degree-based trigonometric helpers (the geometric optics model of the
# algorithm is formulated in degrees).
def _sind(x): return np.sin(np.deg2rad(x))
def _cosd(x): return np.cos(np.deg2rad(x))
def _tand(x):
    x = np.array(x, dtype=float)
    bad = (np.mod(x, 90) == 0) & (np.mod(x, 180) != 0)           # avoid the poles of tan
    x[bad] -= 1e-12
    return np.tan(np.deg2rad(x))
def _atand(x): return np.rad2deg(np.arctan(x))
def _asind(x): return np.rad2deg(np.arcsin(np.clip(x, -1, 1)))


class MSO(ContinuousScheduler):
    """Mirage Search Optimization (He et al., Advances in Engineering Software 2025).

    Each iteration performs a superior-mirage step (exploration) and an
    inferior-mirage step (exploitation); both are based on the geometry of
    light refraction and are followed by (mu + lambda)-style truncation
    selection of the best ``P`` individuals from parents and offspring.
    """

    name = "MSO"
    nfe_per_iter = 1.67

    def step(self, t):
        tau = self.tau
        P, D = self.P, self.D
        g = self.gbest
        # ---- Superior mirage (exploration) -------------------------------
        ac = self.rng.permutation(P - 1) + 1
        o = np.argsort(self.F)
        cv = int(math.ceil(P * (2 / 3) * (1 - tau + 1 / self.pb.max_nfe)))   # number of mirage candidates
        sel = o[ac[:cv]]
        atanh_arg = 1 - tau
        hmax = 5 * (math.atanh(atanh_arg) if abs(atanh_arg) < 1 else 1.0) + 1
        X = self.Z[sel]
        h = np.clip((g[None, :] - X) * self.rng.random(X.shape), 1, hmax)   # cmax = 1
        zf = self.rng.choice([-1, 1], X.shape).astype(float)
        a = self.rng.random(X.shape) * 20
        b = self.rng.random(X.shape) * (45 - a / 2)
        z = self.rng.integers(1, 3, X.shape)
        # Angles A, B, C, D of the refraction geometry, case by case.
        A = np.full(X.shape, 90.0); B = A.copy(); C = A.copy(); Dd = A.copy()
        m1 = z == 1
        C = np.where(m1, b + 90, C); Dd = np.where(m1, 180 - C - a, Dd)
        B = np.where(m1, 180 - 2 * Dd, B); A = np.where(m1, 180 - B + a - 90, A)
        m2 = (z == 2) & (a < b)
        C = np.where(m2, 90 - b, C); Dd = np.where(m2, 90 + a - b, Dd)
        B = np.where(m2, 180 - 2 * Dd, B); A = np.where(m2, 180 - B - a - 90, A)
        m3 = (z == 2) & (a > b)
        C = np.where(m3, 90 - b, C); Dd = np.where(m3, 180 - C - a, Dd)
        B = np.where(m3, 180 - 2 * Dd, B); A = np.where(m3, 180 - B - 90 + a, A)
        zf = np.where(m1 | m2 | m3, zf, 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            dx = (_sind(B) * h * _sind(C)) / (_sind(Dd) * _sind(A)) * zf
        dx = np.nan_to_num(dx, nan=0.0, posinf=0.0, neginf=0.0)
        new1 = self.clip(X + dx)
        F1 = self.evaluate(new1)
        # Truncation selection of the best P among parents and offspring
        allZ = np.vstack([self.Z, new1]); allF = np.concatenate([self.F, F1])
        keep = np.argsort(allF)[:P]
        self.Z, self.F = allZ[keep], allF[keep]
        self._update_best()
        tau = self.tau
        g = self.gbest
        # ---- Inferior mirage (exploitation) ------------------------------
        hh = g[None, :] - self.Z
        is_best = np.all(self.Z == g[None, :], axis=1)
        if is_best.any():
            hh[is_best] = 0.05 * self.rng.choice([-1, 1], (int(is_best.sum()), 1))
        zf = np.sign(hh)
        hh = np.abs(hh * self.rng.random((P, D)))
        gama = self.rng.random((P, D)) * 90 * (1 - tau * 0.99)
        gama = np.maximum(gama, 1e-6)
        with np.errstate(divide="ignore", invalid="ignore"):
            amax = _atand(1.0 / (2 * _tand(gama)))
            amin = _atand((_sind(gama) * _cosd(gama)) / (1 + _sind(gama) ** 2))
            fai = (amax - amin) * self.rng.random((P, 1)) + amin
            omg = _asind(self.rng.random((P, 1)) * _sind(fai + gama))
            xm = (hh / _tand(gama)) - (((hh / _sind(gama)) - (hh * _sind(fai)) / _cosd(fai + gama))
                                        * _cosd(omg)) / _cosd(omg - gama)
        xm = np.nan_to_num(xm, nan=0.0, posinf=0.0, neginf=0.0)
        new2 = self.clip(self.Z + xm * zf)
        F2 = self.evaluate(new2)
        allZ = np.vstack([self.Z, new2]); allF = np.concatenate([self.F, F2])
        keep = np.argsort(allF)[:P]
        self.Z, self.F = allZ[keep], allF[keep]
        self._update_best()


# Registry mapping each algorithm name to its class.
BASELINES = {c.name: c for c in [RIME, COA, HO, SBOA, EEFO, APO, SFOA, MSO]}
