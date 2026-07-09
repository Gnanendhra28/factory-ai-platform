# src/imbalance/samplers.py

from __future__ import annotations

from dataclasses import dataclass

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from .strategy import SamplingStrategy


@dataclass
class SamplingConfiguration:
    """
    Stores configuration for a sampling strategy.
    """

    strategy: SamplingStrategy
    sampler: object | None
    description: str


class SamplingStrategyFactory:
    """
    Factory responsible for creating
    sampling configurations.

    This keeps all sampling logic in one place.
    """

    @staticmethod
    def create(
        strategy: SamplingStrategy,
        random_state: int = 42,
    ) -> SamplingConfiguration:

        if strategy == SamplingStrategy.BASELINE:

            return SamplingConfiguration(
                strategy=strategy,
                sampler=None,
                description="Original Dataset",
            )

        if strategy == SamplingStrategy.CLASS_WEIGHT:

            return SamplingConfiguration(
                strategy=strategy,
                sampler=None,
                description="Use Class Weights",
            )

        if strategy == SamplingStrategy.SMOTE:

            sampler = SMOTE(
                random_state=random_state,
                k_neighbors=5,
            )

            return SamplingConfiguration(
                strategy=strategy,
                sampler=sampler,
                description="Synthetic Minority Oversampling",
            )

        if strategy == SamplingStrategy.RANDOM_UNDERSAMPLING:

            sampler = RandomUnderSampler(
                random_state=random_state,
            )

            return SamplingConfiguration(
                strategy=strategy,
                sampler=sampler,
                description="Random Under Sampling",
            )

        raise ValueError(
            f"Unknown Sampling Strategy : {strategy}"
        )

    @staticmethod
    def available():

        return [
            SamplingStrategy.BASELINE,
            SamplingStrategy.CLASS_WEIGHT,
            SamplingStrategy.SMOTE,
            SamplingStrategy.RANDOM_UNDERSAMPLING,
        ]