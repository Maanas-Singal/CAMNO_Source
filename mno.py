"""
Mycelium Network Optimization (MNO) for Cloud Task Scheduling
=============================================================

Bio-inspired metaheuristic based on the growth patterns of fungal mycelium.
This module contains the original MNO formulation, which is used as the
reference method that CAMNO (``camno.py``) improves upon.

Core mechanisms
---------------
1. Growth (exploration): hyphae branch into unexplored solution regions.
2. Reinforcement (exploitation): nutrient transport strengthens low-fitness
   (i.e. high-quality) paths.
3. Pruning: dead-end connections are eliminated periodically.
4. Nutrient diffusion: information spreads across the network.

Each hypha is a candidate solution and encodes a complete task-to-VM
assignment vector.

Authors
-------
Maanas Singal, Sanchit, Shaharyar Alam Ansari
SCSET, Bennett University, Greater Noida, India
"""

import numpy as np
from typing import List, Callable, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class Hypha:
    """A single mycelium hypha, i.e. one candidate solution of the population."""
    position: np.ndarray       # Task-to-VM assignment vector
    fitness: float = np.inf
    nutrient: float = 1.0      # Nutrient level (quality indicator)
    age: int = 0
    stagnation: int = 0        # Iterations without improvement


@dataclass
class MNOConfig:
    """Hyper-parameters of the MNO algorithm."""
    n_hyphae: int = 30                # Population size
    max_iterations: int = 500
    n_tasks: int = 200                # Problem dimension (number of tasks)
    n_vms: int = 20                   # Number of VMs (size of the value domain)
    # Growth parameters
    growth_rate: float = 0.3          # Probability of branching
    branch_angle: float = 0.4         # Magnitude of exploration step
    # Reinforcement parameters
    reinforcement_rate: float = 0.7   # How much good paths attract others
    diffusion_rate: float = 0.2       # Nutrient diffusion strength
    # Pruning parameters
    prune_threshold: float = 0.15     # Fraction of hyphae to prune each iteration
    max_stagnation: int = 8           # Max iterations before forced pruning
    # Nutrient parameters
    nutrient_decay: float = 0.95      # Nutrient decay per iteration
    nutrient_transfer: float = 0.3    # Nutrient transferred during reinforcement
    # Random seed
    seed: int = 42


class MNOAlgorithm:
    """Mycelium Network Optimization algorithm.

    The algorithm mimics three key biological processes:

    1. GROWTH: hyphae extend into new regions of the search space.
    2. REINFORCEMENT: successful paths receive more nutrients and attract others.
    3. PRUNING: dead-end paths are eliminated to keep the network efficient.

    Parameters
    ----------
    fitness_fn : Callable
        Objective function mapping an assignment vector to a scalar (minimised).
    config : MNOConfig
        Algorithm hyper-parameters.
    """

    def __init__(self, fitness_fn: Callable, config: MNOConfig):
        self.fitness_fn = fitness_fn
        self.config = config
        self.rng = np.random.RandomState(config.seed)
        self.hyphae: List[Hypha] = []
        self.global_best: Optional[Hypha] = None
        self.history: List[dict] = []
        self.improvement_log: List[dict] = []

    def _initialize_population(self):
        """Initialise the hyphae with uniformly random task-to-VM assignments."""
        self.hyphae = []
        for _ in range(self.config.n_hyphae):
            position = self.rng.randint(0, self.config.n_vms, size=self.config.n_tasks)
            fitness = self.fitness_fn(position)
            hypha = Hypha(
                position=position.copy(),
                fitness=fitness,
                nutrient=1.0,
                age=0,
                stagnation=0,
            )
            self.hyphae.append(hypha)

        # Sort by fitness and set global best
        self.hyphae.sort(key=lambda h: h.fitness)
        self.global_best = Hypha(
            position=self.hyphae[0].position.copy(),
            fitness=self.hyphae[0].fitness,
        )

    def _growth_operator(self, hypha: Hypha) -> np.ndarray:
        """Growth operator: extend a hypha into new regions of the search space.

        A random subset of tasks is re-assigned using one of three moves
        (random re-assignment, copy from the global best, or a step to a
        neighbouring VM index), which combines exploration with guidance by
        the best solution found so far.

        Returns
        -------
        np.ndarray
            The new assignment vector (the parent is left unchanged).
        """
        new_pos = hypha.position.copy()
        n_mutations = max(1, int(self.config.n_tasks * self.config.branch_angle * self.rng.random()))

        # Select random tasks to reassign
        mutation_indices = self.rng.choice(self.config.n_tasks, size=n_mutations, replace=False)

        for idx in mutation_indices:
            r = self.rng.random()
            if r < 0.4:
                # Pure exploration: random VM assignment
                new_pos[idx] = self.rng.randint(0, self.config.n_vms)
            elif r < 0.7:
                # Guided growth: move toward global best
                new_pos[idx] = self.global_best.position[idx]
            else:
                # Local growth: try neighboring VMs
                current_vm = new_pos[idx]
                delta = self.rng.choice([-1, 1])
                new_pos[idx] = (current_vm + delta) % self.config.n_vms

        return new_pos

    def _reinforcement_operator(self, hypha: Hypha, neighbors: List[Hypha]) -> np.ndarray:
        """Reinforcement operator: good paths attract nearby hyphae.

        A better neighbour is selected with probability proportional to its
        nutrient level, and a uniform crossover transfers a random subset of
        its assignments to the focal hypha.

        Returns
        -------
        np.ndarray
            The new assignment vector (equal to the parent if no better
            neighbour exists).
        """
        new_pos = hypha.position.copy()

        if not neighbors:
            return new_pos

        # Select a better neighbor proportional to nutrient levels
        better_neighbors = [n for n in neighbors if n.fitness < hypha.fitness]
        if not better_neighbors:
            return new_pos

        # Nutrient-weighted selection (roulette wheel)
        nutrients = np.array([n.nutrient for n in better_neighbors])
        probs = nutrients / (nutrients.sum() + 1e-10)
        selected_idx = self.rng.choice(len(better_neighbors), p=probs)
        selected = better_neighbors[selected_idx]

        # Crossover: inherit some assignments from the better neighbor
        mask = self.rng.random(self.config.n_tasks) < self.config.reinforcement_rate
        new_pos[mask] = selected.position[mask]

        return new_pos

    def _nutrient_diffusion(self):
        """Nutrient diffusion: information propagates through the network.

        The nutrient level of every hypha decays geometrically and is
        replenished in proportion to its min-max normalised fitness, so that
        hyphae near good solutions absorb more nutrients.
        """
        fitnesses = np.array([h.fitness for h in self.hyphae])
        min_f = fitnesses.min()
        max_f = fitnesses.max()
        range_f = max_f - min_f if max_f > min_f else 1.0

        for hypha in self.hyphae:
            # Better fitness -> higher nutrient
            normalized = 1.0 - (hypha.fitness - min_f) / range_f
            hypha.nutrient = (hypha.nutrient * self.config.nutrient_decay +
                              normalized * self.config.diffusion_rate)
            hypha.nutrient = np.clip(hypha.nutrient, 0.01, 2.0)

    def _pruning_operator(self) -> List[Hypha]:
        """Pruning operator: remove dead-end hyphae.

        Stagnant and low-nutrient hyphae are pruned.  The network regenerates
        the pruned hyphae by growth from the best surviving solutions.

        Returns
        -------
        list of Hypha
            Survivors followed by the newly regenerated hyphae.
        """
        n_prune = max(2, int(len(self.hyphae) * self.config.prune_threshold))

        # Sort by composite score: fitness + stagnation penalty + low nutrient penalty
        def prune_score(h: Hypha) -> float:
            return h.fitness + h.stagnation * 10 + (2.0 - h.nutrient) * 5

        self.hyphae.sort(key=prune_score)

        # Keep top hyphae, prune the rest
        survivors = self.hyphae[:len(self.hyphae) - n_prune]

        # Regenerate from best solutions
        new_hyphae = []
        for _ in range(n_prune):
            # Clone a top performer with mutation
            parent_idx = self.rng.randint(0, min(5, len(survivors)))
            parent = survivors[parent_idx]
            child_pos = self._growth_operator(parent)
            child_fitness = self.fitness_fn(child_pos)
            new_hyphae.append(Hypha(
                position=child_pos,
                fitness=child_fitness,
                nutrient=parent.nutrient * 0.8,
                age=0,
                stagnation=0,
            ))

        return survivors + new_hyphae

    def _get_neighbors(self, hypha: Hypha, k: int = 3) -> List[Hypha]:
        """Return the ``k`` nearest neighbours of ``hypha`` in solution space.

        Similarity is measured by the normalised Hamming distance, which is
        appropriate for discrete assignment vectors.
        """
        if len(self.hyphae) <= k:
            return [h for h in self.hyphae if h is not hypha]

        # Hamming distance for discrete solutions
        distances = []
        for h in self.hyphae:
            if h is hypha:
                continue
            dist = np.sum(h.position != hypha.position) / self.config.n_tasks
            distances.append((dist, h))

        distances.sort(key=lambda x: x[0])
        return [d[1] for d in distances[:k]]

    def optimize(self) -> Tuple[np.ndarray, float, List[dict]]:
        """Run the MNO optimisation.

        Each iteration performs (1) growth, (2) reinforcement, (3) nutrient
        diffusion and (4) pruning (every third iteration), followed by an
        update of the global best and of the convergence history.

        Returns
        -------
        tuple
            ``(best_position, best_fitness, history)``, where ``history`` is a
            list of per-iteration statistics.
        """
        self._initialize_population()

        for iteration in range(self.config.max_iterations):
            # Phase 1: Growth
            for i in range(len(self.hyphae)):
                if self.rng.random() < self.config.growth_rate:
                    new_pos = self._growth_operator(self.hyphae[i])
                    new_fitness = self.fitness_fn(new_pos)

                    # Greedy acceptance of improving moves only
                    if new_fitness < self.hyphae[i].fitness:
                        self.hyphae[i].position = new_pos
                        self.hyphae[i].fitness = new_fitness
                        self.hyphae[i].stagnation = 0
                        self.hyphae[i].nutrient += self.config.nutrient_transfer
                    else:
                        self.hyphae[i].stagnation += 1

            # Phase 2: Reinforcement
            for i in range(len(self.hyphae)):
                neighbors = self._get_neighbors(self.hyphae[i])
                if self.rng.random() < self.config.reinforcement_rate:
                    new_pos = self._reinforcement_operator(self.hyphae[i], neighbors)
                    new_fitness = self.fitness_fn(new_pos)

                    if new_fitness < self.hyphae[i].fitness:
                        self.hyphae[i].position = new_pos
                        self.hyphae[i].fitness = new_fitness
                        self.hyphae[i].stagnation = 0

            # Phase 3: Nutrient diffusion
            self._nutrient_diffusion()

            # Phase 4: Pruning (every few iterations)
            if iteration > 0 and iteration % 3 == 0:
                self.hyphae = self._pruning_operator()

            # Update global best
            for h in self.hyphae:
                if h.fitness < self.global_best.fitness:
                    self.global_best.position = h.position.copy()
                    self.global_best.fitness = h.fitness

            # Age all hyphae
            for h in self.hyphae:
                h.age += 1

            # Record history
            fitnesses = [h.fitness for h in self.hyphae]
            record = {
                'iteration': iteration,
                'best_fitness': self.global_best.fitness,
                'mean_fitness': np.mean(fitnesses),
                'std_fitness': np.std(fitnesses),
                'n_hyphae': len(self.hyphae),
                'mean_nutrient': np.mean([h.nutrient for h in self.hyphae]),
            }
            self.history.append(record)

            if iteration % 50 == 0:
                self.improvement_log.append({
                    'iteration': iteration,
                    'best_fitness': self.global_best.fitness,
                })

        self.improvement_log.append({
            'iteration': self.config.max_iterations - 1,
            'best_fitness': self.global_best.fitness,
        })

        return self.global_best.position.copy(), self.global_best.fitness, self.history
