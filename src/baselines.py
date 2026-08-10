"""Baselines reproducibles para ASL: MLP y SVM lineal con PCA.

El MLP reutiliza los DataLoaders de ``src.cnn``. El baseline clásico usa una
representación independiente, en escala de grises y 32x32, para que un SVM sea
computacionalmente viable sin incorporar características entrenadas por una
CNN. Todos los transformadores del pipeline se ajustan exclusivamente con
train; validation escoge C y test queda para el resultado final.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
import torch
from torch import nn


class FullyConnectedClassifier(nn.Module):
    """Red densa que recibe las imágenes RGB 64x64 aplanadas."""

    def __init__(self, n_classes: int, image_size: int = 64, hidden_units: int = 512, dropout: float = 0.40):
        super().__init__()
        if n_classes < 2 or image_size < 1:
            raise ValueError("n_classes debe ser >= 2 e image_size positivo.")
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * image_size * image_size, hidden_units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_units, n_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.network(inputs)


def classical_features(manifest: pd.DataFrame, image_size: int = 32) -> np.ndarray:
    """Carga píxeles grayscale normalizados para el SVM, sin ajustar parámetros."""
    if "filepath" not in manifest:
        raise ValueError("El manifiesto debe contener la columna filepath.")
    rows: list[np.ndarray] = []
    for raw_path in manifest["filepath"]:
        with Image.open(raw_path) as image:
            image = image.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
            rows.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
    if not rows:
        raise ValueError("El manifiesto no contiene imágenes.")
    return np.stack(rows)


def make_linear_svm(c: float, pca_components: int = 150, seed: int = 3084) -> Pipeline:
    """Construye un pipeline cuyos pasos se entrenarán solamente con train."""
    if c <= 0 or pca_components < 1:
        raise ValueError("C y pca_components deben ser positivos.")
    return Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=pca_components, whiten=True, random_state=seed, svd_solver="randomized")),
            ("svm", LinearSVC(C=c, dual=False, max_iter=5_000, random_state=seed)),
        ]
    )


def select_linear_svm(
    x_train: np.ndarray,
    y_train: Sequence[str],
    x_validation: np.ndarray,
    y_validation: Sequence[str],
    c_values: Sequence[float] = (0.1, 1.0),
    pca_components: int = 150,
    seed: int = 3084,
) -> tuple[Pipeline, pd.DataFrame, float]:
    """Selecciona C por F1 macro de validación, sin consultar test."""
    if not c_values:
        raise ValueError("c_values debe contener al menos un valor.")
    started = time.perf_counter()
    # La transformación no depende de C: se ajusta una sola vez con train para
    # que las variantes comparen exactamente las mismas características.
    scaler = StandardScaler().fit(x_train)
    pca = PCA(n_components=pca_components, whiten=True, random_state=seed, svd_solver="randomized")
    x_train_reduced = pca.fit_transform(scaler.transform(x_train))
    x_validation_reduced = pca.transform(scaler.transform(x_validation))
    preprocessing_time = time.perf_counter() - started

    candidates: list[tuple[float, Pipeline, float]] = []
    records: list[dict[str, float]] = []
    for c in c_values:
        classifier_started = time.perf_counter()
        classifier = LinearSVC(C=float(c), dual=False, max_iter=5_000, random_state=seed)
        classifier.fit(x_train_reduced, y_train)
        classifier_time = time.perf_counter() - classifier_started
        model = Pipeline([("scale", scaler), ("pca", pca), ("svm", classifier)])
        validation_f1 = float(f1_score(y_validation, classifier.predict(x_validation_reduced), average="macro", zero_division=0))
        candidates.append((float(c), model, validation_f1))
        records.append({
            "C": float(c),
            "f1_macro_validation": validation_f1,
            "tiempo_svm_s": classifier_time,
            "tiempo_preprocesamiento_compartido_s": preprocessing_time,
        })
    # En empate se favorece el C menor (modelo con regularización más fuerte).
    selected = max(candidates, key=lambda item: (item[2], -item[0]))
    return selected[1], pd.DataFrame(records).sort_values("C").reset_index(drop=True), time.perf_counter() - started
