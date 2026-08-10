"""Utilidades reproducibles para el Laboratorio 3 de Data Science."""

from src.preprocessing import (
    DEFAULT_IMAGE_SIZE,
    load_split_manifests,
    preprocess_batch,
    preprocess_image,
    validate_split_integrity,
)
from src.evaluation import comparison_template, evaluate_classification
from src.baselines import FullyConnectedClassifier, classical_features, select_linear_svm

__all__ = [
    "DEFAULT_IMAGE_SIZE",
    "load_split_manifests",
    "preprocess_batch",
    "preprocess_image",
    "validate_split_integrity",
    "comparison_template",
    "evaluate_classification",
    "FullyConnectedClassifier",
    "classical_features",
    "select_linear_svm",
]
