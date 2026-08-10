"""Genera los entregables de análisis exploratorio para el avance del Lab 3.

Ejemplo (desde la raíz del repositorio):
    python -m src.eda --dataset-dir data/raw --sample-per-class 600
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
# El EDA se ejecuta también desde terminales sin interfaz gráfica (CI o servidores).
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from PIL import Image

from src.data import (build_manifest, build_summary, download_asl_alphabet, save_splits,
                      save_summary, stratified_split, validate_images)


def plot_class_distribution(manifest: pd.DataFrame, output_path: Path) -> None:
    counts = manifest["label"].value_counts().sort_index()
    fig, axis = plt.subplots(figsize=(14, 5.5))
    sns.barplot(x=counts.index, y=counts.values, hue=counts.index, palette="viridis", legend=False, ax=axis)
    axis.set(title="Distribución de imágenes seleccionadas por clase", xlabel="Clase ASL", ylabel="Número de imágenes")
    axis.tick_params(axis="x", rotation=45)
    axis.bar_label(axis.containers[0], padding=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_examples(manifest: pd.DataFrame, output_path: Path, seed: int) -> None:
    """Muestra cinco letras y cuatro variaciones de una misma letra (A)."""
    available = sorted(manifest["label"].unique())
    preferred = [label for label in ["A", "B", "C", "D", "E"] if label in available]
    selected = preferred if len(preferred) == 5 else available[:5]
    rng = manifest.sample(frac=1, random_state=seed)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for column, label in enumerate(selected):
        row = rng[rng["label"] == label].iloc[0]
        with Image.open(row.filepath) as image:
            axes[0, column].imshow(image.convert("RGB"))
        axes[0, column].set_title(f"Clase {label}")
        axes[0, column].axis("off")
    repeated_label = selected[0]
    variations = rng[rng["label"] == repeated_label].head(5)
    for column, (_, row) in enumerate(variations.iterrows()):
        with Image.open(row.filepath) as image:
            axes[1, column].imshow(image.convert("RGB"))
        axes[1, column].set_title(f"{repeated_label} - muestra {column + 1}")
        axes[1, column].axis("off")
    fig.suptitle("Ejemplos de señas y variabilidad dentro de una clase", y=1.01, fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_split_distribution(splits: dict[str, pd.DataFrame], output_path: Path) -> None:
    frame = pd.concat([data.assign(split=name) for name, data in splits.items()])
    counts = frame.groupby(["label", "split"]).size().reset_index(name="images")
    fig, axis = plt.subplots(figsize=(15, 6))
    sns.barplot(data=counts, x="label", y="images", hue="split", palette="colorblind", ax=axis)
    axis.set(title="Distribución estratificada por partición", xlabel="Clase ASL", ylabel="Número de imágenes")
    axis.tick_params(axis="x", rotation=45)
    axis.legend(title="Partición")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_eda_report(summary: dict, output_path: Path, sample_per_class: int | None, validation_size: float, test_size: float) -> None:
    inspection = summary["inspection"]
    counts = summary["class_counts"]
    min_count, max_count = min(counts.values()), max(counts.values())
    sample_text = "todas las imágenes disponibles" if sample_per_class is None else f"hasta {sample_per_class} imágenes por clase"
    report = f"""# Avance - análisis exploratorio del dataset ASL Alphabet

## 1. Alcance y muestra analizada

Se seleccionaron **{summary['n_images_selected']:,} imágenes** de **{summary['n_classes']} clases**, usando {sample_text}. La semilla aleatoria fue `{summary['seed']}`, por lo que la selección y las particiones pueden reproducirse.

La distribución seleccionada va de **{min_count}** a **{max_count}** imágenes por clase. Revise `fig_01_distribucion_clases.png`: si todas las barras tienen la misma altura, la submuestra quedó balanceada; si no, debe indicarse en el informe qué clases disponían de menos imágenes.

## 2. Calidad y estructura de las imágenes

Se inspeccionaron {inspection['n_checked']} archivos: {inspection['n_valid']} válidos y {inspection['n_invalid']} inválidos. Formatos observados: `{inspection['formats']}`. Modos de color observados: `{inspection['modes']}`. Dimensiones observadas: `{inspection['dimensions']}`.

Estas imágenes son fotografías de manos, no dígitos binarios como MNIST. Por ello, el color, fondo, iluminación y posición de la mano pueden afectar la predicción. La figura `fig_02_ejemplos_y_variabilidad.png` evidencia tanto la diversidad entre letras como la variabilidad dentro de una misma letra.

## 3. Partición para modelado

Se creó una partición estratificada de **{1 - validation_size - test_size:.0%} entrenamiento**, **{validation_size:.0%} validación** y **{test_size:.0%} prueba**. Tamaños: `{summary['split_sizes']}`. La estratificación mantiene la proporción de cada letra en las tres particiones; `fig_03_distribucion_splits.png` permite verificarlo visualmente.

El conjunto de validación se usará para seleccionar arquitecturas e hiperparámetros. El conjunto de prueba se reserva para la comparación final de los modelos, evitando fuga de información.

## 4. Confusiones visuales esperadas

Antes de entrenar, se anticipan confusiones entre señas con siluetas similares, especialmente **M/N/S** y **U/V/R**. Esta es una hipótesis de dominio, no una conclusión definitiva: debe contrastarse posteriormente con las matrices de confusión. También conviene inspeccionar errores causados por rotación, distancia a la cámara, iluminación y fondo.

## 5. Archivos generados

- `data/processed/train.csv`, `validation.csv`, `test.csv`: rutas y etiquetas de las particiones.
- `reports/tables/dataset_summary.json`: resumen auditable del análisis.
- `reports/figures/fig_01_distribucion_clases.png`: balance de clases.
- `reports/figures/fig_02_ejemplos_y_variabilidad.png`: ejemplos de cinco letras y variabilidad de una clase.
- `reports/figures/fig_03_distribucion_splits.png`: validación visual de la división estratificada.
"""
    output_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="EDA reproducible para ASL Alphabet.")
    parser.add_argument("--dataset-dir", help="Carpeta descargada desde Kaggle o su carpeta padre.")
    parser.add_argument("--download-kaggle", action="store_true", help="Descarga grassknoted/asl-alphabet con KaggleHub.")
    parser.add_argument("--sample-per-class", type=int, default=600, help="Máximo de imágenes por clase; use 0 para todas.")
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--test-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=3084)
    parser.add_argument("--inspection-size", type=int, default=300, help="Número de imágenes para verificar formato/dimensiones.")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--reports-dir", default="reports")
    args = parser.parse_args()
    if not args.dataset_dir and not args.download_kaggle:
        parser.error("Indique --dataset-dir o use --download-kaggle.")
    if args.dataset_dir and args.download_kaggle:
        parser.error("Use solo una fuente: --dataset-dir o --download-kaggle.")
    sample_per_class = None if args.sample_per_class == 0 else args.sample_per_class

    processed_dir, reports_dir = Path(args.processed_dir), Path(args.reports_dir)
    figures_dir, tables_dir = reports_dir / "figures", reports_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = download_asl_alphabet("data/raw") if args.download_kaggle else args.dataset_dir
    if args.download_kaggle:
        print(f"Dataset disponible en: {dataset_dir}")
    manifest, class_root = build_manifest(dataset_dir, sample_per_class, args.seed)
    inspection = validate_images(manifest["filepath"], max_images=args.inspection_size)
    splits = stratified_split(manifest, args.validation_size, args.test_size, args.seed)
    save_splits(splits, processed_dir)
    summary = build_summary(manifest, splits, inspection, class_root, args.seed)
    save_summary(summary, tables_dir)
    plot_class_distribution(manifest, figures_dir / "fig_01_distribucion_clases.png")
    plot_examples(manifest, figures_dir / "fig_02_ejemplos_y_variabilidad.png", args.seed)
    plot_split_distribution(splits, figures_dir / "fig_03_distribucion_splits.png")
    write_eda_report(summary, reports_dir / "AVANCE_EDA.md", sample_per_class, args.validation_size, args.test_size)
    print(f"EDA completado: {summary['n_images_selected']:,} imágenes de {summary['n_classes']} clases.")
    print(f"Datos procesados: {processed_dir.resolve()}")
    print(f"Informe: {(reports_dir / 'AVANCE_EDA.md').resolve()}")


if __name__ == "__main__":
    main()
