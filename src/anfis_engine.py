"""Transparent NumPy implementation of a first-order TSK ANFIS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChromosomeLayout:
    """Defines how a flat chromosome maps into ANFIS tensors."""

    n_features: int
    n_rules: int

    @property
    def premise_size(self) -> int:
        """Returns the number of encoded Gaussian premise values."""
        return self.n_rules * self.n_features * 2

    @property
    def consequent_size(self) -> int:
        """Returns the number of first-order Sugeno consequent values."""
        return self.n_rules * (self.n_features + 1)

    @property
    def mask_size(self) -> int:
        """Returns the number of rule-mask genes."""
        return self.n_rules

    @property
    def total_size(self) -> int:
        """Returns total chromosome length."""
        return self.premise_size + self.consequent_size + self.mask_size


class ANFISEngine:
    """Evaluates a 5-layer TSK ANFIS from a real-valued chromosome."""

    def __init__(
        self,
        n_features: int,
        n_rules: int = 12,
        sigma_floor: float = 0.1,
        sigma_ceiling: float = 5.0,
    ):
        """Initializes the ANFIS engine.

        Args:
            n_features: Number of scaled input features.
            n_rules: Number of fuzzy rules represented by the chromosome.
            sigma_floor: Minimum Gaussian spread used for numerical stability.
            sigma_ceiling: Maximum Gaussian spread used for stable memberships.
        """
        self.layout = ChromosomeLayout(n_features=n_features, n_rules=n_rules)
        self.sigma_floor = sigma_floor
        self.sigma_ceiling = sigma_ceiling

    def decode(self, chromosome: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decodes a flat chromosome into premise, consequent, and mask tensors.

        Args:
            chromosome: Real-valued vector containing all ANFIS genes.

        Returns:
            Tuple of centers, sigmas, consequent coefficients, and binary mask.
        """
        layout = self.layout
        premise = chromosome[: layout.premise_size].reshape(layout.n_rules, layout.n_features, 2)
        centers = np.clip(premise[:, :, 0], 0.0, 1.0)
        sigmas = np.clip(np.abs(premise[:, :, 1]), self.sigma_floor, self.sigma_ceiling)

        start = layout.premise_size
        end = start + layout.consequent_size
        consequents = chromosome[start:end].reshape(layout.n_rules, layout.n_features + 1)

        mask_raw = chromosome[end : end + layout.mask_size]
        mask = (mask_raw >= 0.5).astype(float)
        if mask.sum() == 0:
            mask[int(np.argmax(mask_raw))] = 1.0

        return centers, sigmas, consequents, mask

    @staticmethod
    def sigmoid(logits: np.ndarray) -> np.ndarray:
        """Maps logits to probabilities with numerical clipping.

        Args:
            logits: Raw ANFIS outputs.

        Returns:
            Probabilities in [0, 1].
        """
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))

    def normalized_firing_strengths(self, x: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        """Computes normalized rule firing strengths.

        Args:
            x: Scaled feature matrix.
            chromosome: Encoded ANFIS parameters.

        Returns:
            Matrix with shape (n_samples, n_rules).
        """
        centers, sigmas, _, mask = self.decode(chromosome)
        diff = (x[:, None, :] - centers[None, :, :]) / sigmas[None, :, :]
        memberships = np.exp(-0.5 * np.square(diff))
        firing = np.prod(memberships, axis=2) * mask[None, :]
        firing_sum = np.sum(firing, axis=1, keepdims=True)
        return firing / np.maximum(firing_sum, 1e-12)

    def consequent_design_matrix(self, x: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        """Builds the least-squares design matrix for consequent parameters.

        Args:
            x: Scaled feature matrix.
            chromosome: Encoded ANFIS parameters.

        Returns:
            Weighted Sugeno design matrix with one block per rule.
        """
        normalized = self.normalized_firing_strengths(x, chromosome)
        x_with_bias = np.column_stack([x, np.ones(len(x))])
        return (normalized[:, :, None] * x_with_bias[:, None, :]).reshape(len(x), -1)

    def forward(self, x: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        """Runs all five ANFIS layers and returns logits.

        Layer 1 computes Gaussian membership grades. Layer 2 multiplies
        feature memberships into rule firing strengths. Layer 3 normalizes
        firing strengths. Layer 4 computes first-order Sugeno outputs. Layer 5
        aggregates normalized rule outputs.

        Args:
            x: Scaled feature matrix with shape (n_samples, n_features).
            chromosome: Encoded ANFIS parameters.

        Returns:
            Raw logits before sigmoid activation.
        """
        _, _, consequents, _ = self.decode(chromosome)
        normalized = self.normalized_firing_strengths(x, chromosome)
        linear_terms = x @ consequents[:, :-1].T + consequents[:, -1][None, :]
        return np.sum(normalized * linear_terms, axis=1)

    def predict_proba(self, x: np.ndarray, chromosome: np.ndarray) -> np.ndarray:
        """Computes class-one probabilities.

        Args:
            x: Scaled feature matrix.
            chromosome: Encoded ANFIS parameters.

        Returns:
            Probabilities from sigmoid(logits).
        """
        return self.sigmoid(self.forward(x, chromosome))

    def predict(self, x: np.ndarray, chromosome: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Converts ANFIS probabilities into binary labels.

        Args:
            x: Scaled feature matrix.
            chromosome: Encoded ANFIS parameters.
            threshold: Classification threshold.

        Returns:
            Binary predictions.
        """
        return (self.predict_proba(x, chromosome) >= threshold).astype(int)

    def active_rule_count(self, chromosome: np.ndarray) -> int:
        """Counts rules enabled by the sparsity mask.

        Args:
            chromosome: Encoded ANFIS parameters.

        Returns:
            Number of active fuzzy rules.
        """
        return int(self.decode(chromosome)[3].sum())

    def fit_consequents_least_squares(
        self,
        chromosome: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        ridge: float = 1e-4,
    ) -> np.ndarray:
        """Performs local least-squares optimization on consequent parameters.

        Premise centers, sigmas, and sparsity mask are kept unchanged. Targets
        are transformed to logits so the downstream sigmoid remains calibrated.

        Args:
            chromosome: Best GA chromosome.
            x: Training feature matrix.
            y: Binary training labels.
            ridge: Small L2 stabilizer for the normal equation.

        Returns:
            Chromosome with updated consequent parameters.
        """
        tuned = chromosome.copy()
        design = self.consequent_design_matrix(x, tuned)
        clipped_y = np.where(y.astype(float) >= 0.5, 0.9, 0.1)
        target_logits = np.log(clipped_y / (1.0 - clipped_y))
        lhs = design.T @ design + ridge * np.eye(design.shape[1])
        rhs = design.T @ target_logits
        theta = np.linalg.pinv(lhs) @ rhs

        start = self.layout.premise_size
        end = start + self.layout.consequent_size
        tuned[start:end] = theta
        return tuned
