"""
Baseline Metaheuristic Algorithms for Cloud Task Scheduling
===========================================================

Discrete adaptations of four classical population-based metaheuristics:

* Particle Swarm Optimization (PSO)    -- Kennedy & Eberhart, 1995
* Grey Wolf Optimizer (GWO)            -- Mirjalili et al., 2014
* Whale Optimization Algorithm (WOA)   -- Mirjalili & Lewis, 2016
* Genetic Algorithm (GA)               -- Holland, 1975

All algorithms are adapted to the discrete task-to-VM assignment problem
(each decision variable takes a value in ``{0, ..., n_vms - 1}``) and share
the same interface: ``Algorithm(fitness_fn, config).optimize()`` returns
``(best_position, best_fitness, history)``.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

import numpy as np
from typing import Callable, Tuple, List, Optional
from dataclasses import dataclass


# ============================================================
# Particle Swarm Optimization (PSO)
# ============================================================

@dataclass
class PSOConfig:
    """Hyper-parameters of the discrete PSO."""
    n_particles: int = 30
    max_iterations: int = 500
    w: float = 0.7        # Inertia weight
    c1: float = 1.5       # Cognitive coefficient
    c2: float = 1.5       # Social coefficient
    n_tasks: int = 200
    n_vms: int = 20
    seed: int = 42


class PSOAlgorithm:
    """Discrete PSO with a sigmoid transfer function.

    Velocities are updated with the canonical rule (linearly decreasing
    inertia, cognitive and social terms); the sigmoid of each velocity
    component gives the probability that the corresponding task is
    re-assigned to a uniformly random VM.
    """

    def __init__(self, fitness_fn: Callable, config: PSOConfig):
        self.fitness_fn = fitness_fn
        self.config = config
        self.rng = np.random.RandomState(config.seed)

    def optimize(self) -> Tuple[np.ndarray, float, List[dict]]:
        """Run PSO and return ``(best_position, best_fitness, history)``."""
        n = self.config.n_particles
        dim = self.config.n_tasks

        # Initialize positions and velocities
        positions = self.rng.randint(0, self.config.n_vms, size=(n, dim))
        velocities = self.rng.uniform(-1, 1, size=(n, dim))

        # Evaluate initial population
        fitnesses = np.array([self.fitness_fn(p) for p in positions])
        pbest_pos = positions.copy()
        pbest_fit = fitnesses.copy()
        gbest_idx = np.argmin(fitnesses)
        gbest_pos = positions[gbest_idx].copy()
        gbest_fit = fitnesses[gbest_idx]

        history = []

        for iteration in range(self.config.max_iterations):
            w = self.config.w * (1 - iteration / self.config.max_iterations)  # Decreasing inertia

            for i in range(n):
                r1 = self.rng.random(dim)
                r2 = self.rng.random(dim)

                # Update velocity
                velocities[i] = (
                    w * velocities[i] +
                    self.config.c1 * r1 * (pbest_pos[i] - positions[i]) +
                    self.config.c2 * r2 * (gbest_pos - positions[i])
                )

                # Update position using sigmoid transfer
                sigmoid = 1.0 / (1.0 + np.exp(-np.clip(velocities[i], -10, 10)))
                transfer_prob = sigmoid
                mask = self.rng.random(dim) < transfer_prob

                # Where the transfer fires, a random VM is drawn; elsewhere the
                # current assignment is retained.
                new_pos = positions[i].copy()
                random_positions = self.rng.randint(0, self.config.n_vms, size=dim)
                new_pos[mask] = random_positions[mask]

                positions[i] = new_pos

            # Evaluate the new positions and update personal / global bests
            for i in range(n):
                f = self.fitness_fn(positions[i])
                fitnesses[i] = f
                if f < pbest_fit[i]:
                    pbest_pos[i] = positions[i].copy()
                    pbest_fit[i] = f
                    if f < gbest_fit:
                        gbest_pos = positions[i].copy()
                        gbest_fit = f

            history.append({
                'iteration': iteration,
                'best_fitness': gbest_fit,
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
            })

        return gbest_pos.copy(), gbest_fit, history


# ============================================================
# Grey Wolf Optimizer (GWO)
# ============================================================

@dataclass
class GWOConfig:
    """Hyper-parameters of the discrete GWO."""
    n_wolves: int = 30
    max_iterations: int = 500
    n_tasks: int = 200
    n_vms: int = 20
    seed: int = 42


class GWOAlgorithm:
    """Discrete GWO: the pack follows the alpha, beta and delta wolves.

    The continuous GWO update is computed first and then discretised with a
    sigmoid transfer: each dimension is either re-sampled uniformly at random
    or rounded to the nearest VM index (modulo ``n_vms``).
    """

    def __init__(self, fitness_fn: Callable, config: GWOConfig):
        self.fitness_fn = fitness_fn
        self.config = config
        self.rng = np.random.RandomState(config.seed)

    def optimize(self) -> Tuple[np.ndarray, float, List[dict]]:
        """Run GWO and return ``(best_position, best_fitness, history)``."""
        n = self.config.n_wolves
        dim = self.config.n_tasks

        positions = self.rng.randint(0, self.config.n_vms, size=(n, dim))
        fitnesses = np.array([self.fitness_fn(p) for p in positions])

        # Sort wolves by fitness; the three best act as alpha, beta and delta
        sorted_idx = np.argsort(fitnesses)
        alpha_pos = positions[sorted_idx[0]].copy()
        alpha_fit = fitnesses[sorted_idx[0]]
        beta_pos = positions[sorted_idx[1]].copy()
        beta_fit = fitnesses[sorted_idx[1]]
        delta_pos = positions[sorted_idx[2]].copy()
        delta_fit = fitnesses[sorted_idx[2]]

        history = []

        for iteration in range(self.config.max_iterations):
            a = 2.0 - 2.0 * iteration / self.config.max_iterations  # Linearly decreased from 2 to 0

            for i in range(n):
                r1 = self.rng.random(dim)
                r2 = self.rng.random(dim)
                r3 = self.rng.random(dim)
                r4 = self.rng.random(dim)
                r5 = self.rng.random(dim)
                r6 = self.rng.random(dim)

                # Vectorised influence of the alpha, beta and delta wolves
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                x1 = alpha_pos - A1 * np.abs(C1 * alpha_pos - positions[i])

                A2 = 2 * a * r3 - a
                C2 = 2 * r4
                x2 = beta_pos - A2 * np.abs(C2 * beta_pos - positions[i])

                A3 = 2 * a * r5 - a
                C3 = 2 * r6
                x3 = delta_pos - A3 * np.abs(C3 * delta_pos - positions[i])

                x_new = (x1 + x2 + x3) / 3.0

                # Discretise using a sigmoid transfer (vectorised)
                sigmoid = 1.0 / (1.0 + np.exp(-np.clip(x_new / self.config.n_vms, -10, 10)))
                rand_vals = self.rng.random(dim)
                explore_mask = rand_vals < sigmoid
                positions[i][explore_mask] = self.rng.randint(0, self.config.n_vms, size=explore_mask.sum())
                positions[i][~explore_mask] = np.round(x_new[~explore_mask]).astype(int) % self.config.n_vms

            # Evaluate and update alpha, beta, delta
            for i in range(n):
                f = self.fitness_fn(positions[i])
                fitnesses[i] = f

            sorted_idx = np.argsort(fitnesses)
            alpha_pos = positions[sorted_idx[0]].copy()
            alpha_fit = fitnesses[sorted_idx[0]]
            beta_pos = positions[sorted_idx[1]].copy()
            beta_fit = fitnesses[sorted_idx[1]]
            if len(sorted_idx) > 2:
                delta_pos = positions[sorted_idx[2]].copy()
                delta_fit = fitnesses[sorted_idx[2]]

            history.append({
                'iteration': iteration,
                'best_fitness': alpha_fit,
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
            })

        return alpha_pos.copy(), alpha_fit, history


# ============================================================
# Whale Optimization Algorithm (WOA)
# ============================================================

@dataclass
class WOAConfig:
    """Hyper-parameters of the discrete WOA."""
    n_whales: int = 30
    max_iterations: int = 500
    n_tasks: int = 200
    n_vms: int = 20
    seed: int = 42


class WOAAlgorithm:
    """Discrete WOA with encircling, random search and spiral bubble-net moves.

    As in GWO, the continuous update is discretised by a sigmoid transfer;
    a candidate replaces the current whale only if it improves its fitness.
    """

    def __init__(self, fitness_fn: Callable, config: WOAConfig):
        self.fitness_fn = fitness_fn
        self.config = config
        self.rng = np.random.RandomState(config.seed)

    def optimize(self) -> Tuple[np.ndarray, float, List[dict]]:
        """Run WOA and return ``(best_position, best_fitness, history)``."""
        n = self.config.n_whales
        dim = self.config.n_tasks

        positions = self.rng.randint(0, self.config.n_vms, size=(n, dim))
        fitnesses = np.array([self.fitness_fn(p) for p in positions])
        best_idx = np.argmin(fitnesses)
        best_pos = positions[best_idx].copy()
        best_fit = fitnesses[best_idx]

        history = []

        for iteration in range(self.config.max_iterations):
            a = 2.0 - 2.0 * iteration / self.config.max_iterations
            a2 = -1.0 + iteration * (-1.0) / self.config.max_iterations

            for i in range(n):
                r = self.rng.random()
                A = 2 * a * r - a
                C = 2 * self.rng.random()
                p = self.rng.random()
                b = 1.0  # Spiral constant
                l = self.rng.uniform(-1, 1)

                new_pos = positions[i].copy()

                if p < 0.5:
                    if abs(A) < 1:
                        # Encircling prey (exploitation), vectorised
                        D = np.abs(C * best_pos - positions[i])
                        new_pos = best_pos - A * D
                    else:
                        # Search for prey (exploration), vectorised
                        rand_idx = self.rng.randint(0, n)
                        D = np.abs(C * positions[rand_idx] - positions[i])
                        new_pos = positions[rand_idx] - A * D
                else:
                    # Spiral (bubble-net) update, vectorised
                    D_prime = np.abs(best_pos - positions[i])
                    new_pos = D_prime * np.exp(b * l) * np.cos(2 * np.pi * l) + best_pos

                # Discretise, vectorised
                sigmoid = 1.0 / (1.0 + np.exp(-np.clip(new_pos / self.config.n_vms, -10, 10)))
                rand_vals = self.rng.random(dim)
                explore_mask = rand_vals < sigmoid
                new_pos[explore_mask] = self.rng.randint(0, self.config.n_vms, size=explore_mask.sum())
                new_pos[~explore_mask] = np.round(new_pos[~explore_mask]).astype(int) % self.config.n_vms

                f = self.fitness_fn(new_pos)
                if f < fitnesses[i]:
                    positions[i] = new_pos
                    fitnesses[i] = f
                    if f < best_fit:
                        best_pos = new_pos.copy()
                        best_fit = f

            history.append({
                'iteration': iteration,
                'best_fitness': best_fit,
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
            })

        return best_pos.copy(), best_fit, history


# ============================================================
# Genetic Algorithm (GA)
# ============================================================

@dataclass
class GAConfig:
    """Hyper-parameters of the genetic algorithm."""
    pop_size: int = 30
    max_iterations: int = 500
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    tournament_size: int = 3
    n_tasks: int = 200
    n_vms: int = 20
    seed: int = 42


class GAAlgorithm:
    """Generational GA with tournament selection, one-point crossover,
    per-gene uniform mutation and single-individual elitism."""

    def __init__(self, fitness_fn: Callable, config: GAConfig):
        self.fitness_fn = fitness_fn
        self.config = config
        self.rng = np.random.RandomState(config.seed)

    def _tournament_select(self, population, fitnesses):
        """Return a copy of the fittest of ``tournament_size`` random individuals."""
        indices = self.rng.choice(len(population), size=self.config.tournament_size, replace=False)
        best_idx = indices[np.argmin(fitnesses[indices])]
        return population[best_idx].copy()

    def _crossover(self, parent1, parent2):
        """One-point crossover applied with probability ``crossover_rate``."""
        if self.rng.random() < self.config.crossover_rate:
            point = self.rng.randint(1, self.config.n_tasks)
            child1 = np.concatenate([parent1[:point], parent2[point:]])
            child2 = np.concatenate([parent2[:point], parent1[point:]])
            return child1, child2
        return parent1.copy(), parent2.copy()

    def _mutate(self, individual):
        """Re-assign each task to a random VM with probability ``mutation_rate``."""
        for i in range(self.config.n_tasks):
            if self.rng.random() < self.config.mutation_rate:
                individual[i] = self.rng.randint(0, self.config.n_vms)
        return individual

    def optimize(self) -> Tuple[np.ndarray, float, List[dict]]:
        """Run the GA and return ``(best_position, best_fitness, history)``."""
        n = self.config.pop_size
        dim = self.config.n_tasks

        # Initialize population
        population = self.rng.randint(0, self.config.n_vms, size=(n, dim))
        fitnesses = np.array([self.fitness_fn(p) for p in population])
        best_idx = np.argmin(fitnesses)
        best_pos = population[best_idx].copy()
        best_fit = fitnesses[best_idx]

        history = []

        for iteration in range(self.config.max_iterations):
            new_population = []

            # Elitism: keep best individual
            elite_idx = np.argmin(fitnesses)
            new_population.append(population[elite_idx].copy())

            # Generate offspring
            while len(new_population) < n:
                parent1 = self._tournament_select(population, fitnesses)
                parent2 = self._tournament_select(population, fitnesses)
                child1, child2 = self._crossover(parent1, parent2)
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                new_population.append(child1)
                if len(new_population) < n:
                    new_population.append(child2)

            population = np.array(new_population[:n])
            fitnesses = np.array([self.fitness_fn(p) for p in population])

            current_best_idx = np.argmin(fitnesses)
            if fitnesses[current_best_idx] < best_fit:
                best_pos = population[current_best_idx].copy()
                best_fit = fitnesses[current_best_idx]

            history.append({
                'iteration': iteration,
                'best_fitness': best_fit,
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
            })

        return best_pos.copy(), best_fit, history
