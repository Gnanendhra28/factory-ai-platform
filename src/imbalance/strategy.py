# src/imbalance/strategy.py

from enum import Enum


class SamplingStrategy(str, Enum):
    """
    Supported sampling strategies for handling
    class imbalance.

    These values are used throughout the project
    to avoid hard-coded strings.
    """

    BASELINE = "baseline"

    CLASS_WEIGHT = "class_weight"

    SMOTE = "smote"

    RANDOM_UNDERSAMPLING = "random_undersampling"
