"""Genetic Algorithm optimizer for ANFIS chromosomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import confusion_matrix, log_loss, roc_auc_score, roc_curve

from src.anfis_engine import ANFISEngine


@dataclass
class GAConfig:
    """Configuration for the evolutionary search."""

    population_size: int = 80
    generations: int = 120
    tournament_size: int = 3
    crossover_probability: float = 0.9
    mutation_probability: float = 0.07
    mask_mutation_probability: float = 0.16
    eta_crossover: float = 12.0
    eta_mutation: float = 20.0
    complexity_penalty: float = 0.002
    minimum_active_rules: int = 6
    maximum_active_rules: int = 10
    elitism_count: int = 2
    diversity_interval: int = 10
    diversity_fraction: float = 0.2
    random_state: int = 42


class GeneticAlgorithm:
    """Optimizes ANFIS premise, consequent, and sparsity genes."""

    def __init__(self, engine: ANFISEngine, config: GAConfig | None = None):
        """Initializes the optimizer.

        Args:
            engine: ANFIS evaluator used by the fitness function.
            config: Optional GAConfig override.
        """
        self.engine = engine
        self.config = config or GAConfig()
        self.rng = np.random.default_rng(self.config.random_state)
        self.lower_bounds, self.upper_bounds = self._build_bounds()

    def _build_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Builds chromosome-wise lower and upper bounds."""
        layout = self.engine.layout
        lower = np.zeros(layout.total_size)
        upper = np.ones(layout.total_size)
        sigma_slice = slice(1, layout.premise_size, 2)
        lower[sigma_slice] = 0.1
        upper[sigma_slice] = 5.0

        consequent_start = layout.premise_size
        consequent_end = consequent_start + layout.consequent_size
        lower[consequent_start:consequent_end] = -5.0
        upper[consequent_start:consequent_end] = 5.0
        return lower, upper

    def initialize_population(self) -> np.ndarray:
        """Creates the initial real-valued chromosome population.

        Returns:
            Population matrix with shape (population_size, chromosome_length).
        """
        population = self.rng.uniform(
            self.lower_bounds,
            self.upper_bounds,
            size=(self.config.population_size, self.engine.layout.total_size),
        )
        sigma_slice = slice(1, self.engine.layout.premise_size, 2)
        population[:, sigma_slice] = self.rng.uniform(0.1, 0.75, size=population[:, sigma_slice].shape)
        return np.array([self.enforce_minimum_active_rules(chromosome) for chromosome in population])

    def current_lambda(self, generation: int) -> float:
        """Computes the generation-adaptive sparsity penalty.

        Args:
            generation: One-indexed generation number.

        Returns:
            Decayed sparsity penalty for the current generation.
        """
        progress = min(max(generation / self.config.generations, 0.0), 1.0)
        return self.config.complexity_penalty * (1.0 - progress)

    def enforce_rule_bounds(self, chromosome: np.ndarray) -> np.ndarray:
        """Ensures a chromosome respects configured active-rule bounds.

        Args:
            chromosome: Candidate chromosome.

        Returns:
            Candidate with mask genes adjusted as needed.
        """
        fixed = chromosome.copy()
        mask_start = self.engine.layout.premise_size + self.engine.layout.consequent_size
        mask_values = fixed[mask_start:]
        active = mask_values >= 0.5
        minimum_rules = min(self.config.minimum_active_rules, self.engine.layout.n_rules)
        missing = minimum_rules - int(active.sum())
        if missing > 0:
            inactive_indices = np.where(~active)[0]
            strongest = inactive_indices[np.argsort(mask_values[inactive_indices])[-missing:]]
            mask_values[strongest] = 1.0
        maximum_rules = min(self.config.maximum_active_rules, self.engine.layout.n_rules)
        active_indices = np.where(mask_values >= 0.5)[0]
        excess = len(active_indices) - maximum_rules
        if excess > 0:
            weakest = active_indices[np.argsort(mask_values[active_indices])[:excess]]
            mask_values[weakest] = 0.0
        fixed[mask_start:] = mask_values
        return fixed

    def enforce_minimum_active_rules(self, chromosome: np.ndarray) -> np.ndarray:
        """Ensures a chromosome has at least the configured active rules.

        Args:
            chromosome: Candidate chromosome.

        Returns:
            Candidate with rule bounds enforced.
        """
        return self.enforce_rule_bounds(chromosome)

    def fitness(self, chromosome: np.ndarray, x: np.ndarray, y: np.ndarray, generation: int = 1) -> float:
        """Computes multi-objective fitness with rule-count complexity penalty.

        Args:
            chromosome: Candidate solution.
            x: Training feature matrix.
            y: Training labels.
            generation: One-indexed generation number.

        Returns:
            Fitness score where higher is better.
        """
        probabilities = np.clip(self.engine.predict_proba(x, chromosome), 1e-6, 1.0 - 1e-6)
        bce = log_loss(y, probabilities, labels=[0, 1])
        try:
            auc = roc_auc_score(y, probabilities)
        except ValueError:
            auc = 0.5
        weighted_error = self.false_negative_weighted_error(y, probabilities)
        active_rules = self.engine.active_rule_count(chromosome)
        lambda_t = self.current_lambda(generation)
        normalized_cost = weighted_error / max((2 * int(np.sum(y == 1))) + int(np.sum(y == 0)), 1)
        fitness = (0.5 * auc) + (0.2 * (1.0 - bce)) + (0.3 * (1.0 - normalized_cost)) - (lambda_t * active_rules)
        if active_rules < self.config.minimum_active_rules:
            fitness *= 0.7
        return float(fitness)

    @staticmethod
    def false_negative_weighted_error(y_true: np.ndarray, probabilities: np.ndarray) -> float:
        """Computes the minimum weighted classification error over ROC thresholds."""
        fpr, tpr, thresholds = roc_curve(y_true, probabilities)
        finite = np.isfinite(thresholds)
        if not np.any(finite):
            predictions = (probabilities >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
            return float((2 * fn) + fp)

        best_cost = np.inf
        for threshold in thresholds[finite]:
            predictions = (probabilities >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
            cost = (2 * fn) + fp
            if cost < best_cost:
                best_cost = cost
        return float(best_cost)

    def evaluate_population(
        self,
        population: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        generation: int = 1,
    ) -> np.ndarray:
        """Evaluates every chromosome in a population.

        Args:
            population: Candidate matrix.
            x: Training features.
            y: Training labels.
            generation: One-indexed generation number.

        Returns:
            Fitness vector.
        """
        return np.array([self.fitness(chromosome, x, y, generation) for chromosome in population])

    def tournament_selection(self, population: np.ndarray, fitnesses: np.ndarray) -> np.ndarray:
        """Selects a parent by tournament selection.

        Args:
            population: Candidate matrix.
            fitnesses: Candidate fitness vector.

        Returns:
            Copy of the selected parent chromosome.
        """
        indices = self.rng.choice(len(population), size=self.config.tournament_size, replace=False)
        winner = indices[int(np.argmax(fitnesses[indices]))]
        return population[winner].copy()

    def sbx_crossover(self, parent_a: np.ndarray, parent_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Applies simulated binary crossover to two parent chromosomes.

        Args:
            parent_a: First parent.
            parent_b: Second parent.

        Returns:
            Two bounded child chromosomes.
        """
        if self.rng.random() > self.config.crossover_probability:
            return parent_a.copy(), parent_b.copy()

        u = self.rng.random(parent_a.shape)
        beta = np.where(
            u <= 0.5,
            np.power(2.0 * u, 1.0 / (self.config.eta_crossover + 1.0)),
            np.power(1.0 / (2.0 * (1.0 - u)), 1.0 / (self.config.eta_crossover + 1.0)),
        )
        child_a = 0.5 * ((1.0 + beta) * parent_a + (1.0 - beta) * parent_b)
        child_b = 0.5 * ((1.0 - beta) * parent_a + (1.0 + beta) * parent_b)
        return self._clip(child_a), self._clip(child_b)

    def polynomial_mutation(self, chromosome: np.ndarray) -> np.ndarray:
        """Applies polynomial mutation to real genes and bit flips to mask genes.

        Args:
            chromosome: Candidate chromosome.

        Returns:
            Mutated and bounded chromosome.
        """
        mutated = chromosome.copy()
        span = self.upper_bounds - self.lower_bounds
        mask = self.rng.random(mutated.shape) < self.config.mutation_probability
        u = self.rng.random(mutated.shape)
        delta = np.where(
            u < 0.5,
            np.power(2.0 * u, 1.0 / (self.config.eta_mutation + 1.0)) - 1.0,
            1.0 - np.power(2.0 * (1.0 - u), 1.0 / (self.config.eta_mutation + 1.0)),
        )
        mutated[mask] = mutated[mask] + delta[mask] * span[mask]

        mask_start = self.engine.layout.premise_size + self.engine.layout.consequent_size
        flip = self.rng.random(self.engine.layout.mask_size) < self.config.mask_mutation_probability
        mask_values = (mutated[mask_start:] >= 0.5).astype(float)
        mask_values[flip] = 1.0 - mask_values[flip]
        minimum_rules = min(self.config.minimum_active_rules, self.engine.layout.n_rules)
        missing = minimum_rules - int(mask_values.sum())
        if missing > 0:
            inactive_indices = np.where(mask_values < 0.5)[0]
            chosen = self.rng.choice(inactive_indices, size=missing, replace=False)
            mask_values[chosen] = 1.0
        mutated[mask_start:] = mask_values
        return self.enforce_rule_bounds(self._clip(mutated))

    def evolve(self, x: np.ndarray, y: np.ndarray, logger) -> tuple[np.ndarray, list[float]]:
        """Runs the full evolutionary search.

        Args:
            x: Training features.
            y: Training labels.
            logger: Logger used for traceable progress updates.

        Returns:
            Best chromosome and generation-level best-fitness history.
        """
        population = self.initialize_population()
        best_chromosome = population[0].copy()
        best_fitness = -np.inf
        history = []

        for generation in range(1, self.config.generations + 1):
            population = np.array([self.enforce_rule_bounds(chromosome) for chromosome in population])
            fitnesses = self.evaluate_population(population, x, y, generation)
            generation_best_idx = int(np.argmax(fitnesses))
            generation_best = float(fitnesses[generation_best_idx])
            history.append(generation_best)

            if generation_best > best_fitness:
                best_fitness = generation_best
                best_chromosome = population[generation_best_idx].copy()

            if generation == 1 or generation % 10 == 0 or generation == self.config.generations:
                active_rules = self.engine.active_rule_count(best_chromosome)
                lambda_t = self.current_lambda(generation)
                diversity = float(np.std(fitnesses))
                logger.info(
                    "generation=%03d best_fitness=%.6f active_rules=%d lambda_t=%.6f diversity=%.6f",
                    generation,
                    best_fitness,
                    active_rules,
                    lambda_t,
                    diversity,
                )

            elite_indices = np.argsort(fitnesses)[-self.config.elitism_count :][::-1]
            next_population = [population[index].copy() for index in elite_indices]
            while len(next_population) < self.config.population_size:
                parent_a = self.tournament_selection(population, fitnesses)
                parent_b = self.tournament_selection(population, fitnesses)
                child_a, child_b = self.sbx_crossover(parent_a, parent_b)
                next_population.append(self.polynomial_mutation(child_a))
                if len(next_population) < self.config.population_size:
                    next_population.append(self.polynomial_mutation(child_b))

            population = np.array(next_population)
            if generation % self.config.diversity_interval == 0 and generation < self.config.generations:
                population = self.inject_diversity(population, x, y, generation)

        return best_chromosome, history

    def _clip(self, chromosome: np.ndarray) -> np.ndarray:
        """Clips a chromosome to its configured bounds."""
        return np.clip(chromosome, self.lower_bounds, self.upper_bounds)

    def inject_diversity(
        self,
        population: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        generation: int,
    ) -> np.ndarray:
        """Replaces the worst population slice with random chromosomes.

        Args:
            population: Current candidate matrix.
            x: Training features.
            y: Training labels.
            generation: Current generation.

        Returns:
            Population with random replacements injected.
        """
        replacement_count = max(1, int(round(self.config.population_size * self.config.diversity_fraction)))
        fitnesses = self.evaluate_population(population, x, y, generation)
        worst_indices = np.argsort(fitnesses)[:replacement_count]
        random_individuals = self.initialize_population()[:replacement_count]
        population[worst_indices] = random_individuals
        return population
