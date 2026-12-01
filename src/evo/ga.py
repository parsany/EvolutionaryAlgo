"""Truncation-selection Genetic Algorithm (top 50% survive, bottom 50% mutated copies)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple, TypeVar

import numpy as np

T = TypeVar("T")


@dataclass
class GenerationStats:
    generation: int
    best_fitness: float
    mean_fitness: float
    median_fitness: float
    elapsed_s: float
    steps_per_sec: float


def truncation_select_and_reproduce(
    population: Sequence[T],
    fitnesses: Sequence[float],
    mutate_fn: Callable[[T, np.random.Generator], T],
    crossover_fn: Optional[Callable[[T, T, np.random.Generator], T]] = None,
    elite_frac: float = 0.5,
    crossover_prob: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[List[T], np.ndarray, np.ndarray]:
    """Rank population by fitness; keep top half unchanged, replace bottom half with mutated offspring.

    Returns:
        new_pop: List of genomes of length len(population) (first n_elite are unchanged survivors).
        is_survivor: Boolean mask of shape (N,) indicating surviving elites.
        ranked_indices: Indices sorted from highest to lowest fitness.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = len(population)
    if n == 0:
        raise ValueError("Population cannot be empty")
    fit_arr = np.asarray(fitnesses, dtype=np.float64)
    ranked_indices = np.argsort(-fit_arr)
    n_elite = max(1, min(n, int(round(n * elite_frac))))

    survivors = [population[int(i)] for i in ranked_indices[:n_elite]]
    new_pop: List[T] = list(survivors)
    is_survivor = np.zeros(n, dtype=bool)
    is_survivor[:n_elite] = True

    for _ in range(n - n_elite):
        p1 = survivors[int(rng.integers(0, n_elite))]
        if crossover_fn is not None and n_elite >= 2 and rng.random() < crossover_prob:
            p2 = survivors[int(rng.integers(0, n_elite))]
            child = crossover_fn(p1, p2, rng)
            child = mutate_fn(child, rng)
        else:
            child = mutate_fn(p1, rng)
        new_pop.append(child)

    return new_pop, is_survivor, ranked_indices
