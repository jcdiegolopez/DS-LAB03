# Avance - análisis exploratorio del dataset ASL Alphabet

## 1. Alcance y muestra analizada

Se seleccionaron **17,400 imágenes** de **29 clases**, usando hasta 600 imágenes por clase. La semilla aleatoria fue `3084`, por lo que la selección y las particiones pueden reproducirse.

La distribución seleccionada va de **600** a **600** imágenes por clase. Revise `fig_01_distribucion_clases.png`: si todas las barras tienen la misma altura, la submuestra quedó balanceada; si no, debe indicarse en el informe qué clases disponían de menos imágenes.

## 2. Calidad y estructura de las imágenes

Se inspeccionaron 300 archivos: 300 válidos y 0 inválidos. Formatos observados: `{'JPEG': 300}`. Modos de color observados: `{'RGB': 300}`. Dimensiones observadas: `{'200x200': 300}`.

Estas imágenes son fotografías de manos, no dígitos binarios como MNIST. Por ello, el color, fondo, iluminación y posición de la mano pueden afectar la predicción. La figura `fig_02_ejemplos_y_variabilidad.png` evidencia tanto la diversidad entre letras como la variabilidad dentro de una misma letra.

## 3. Partición para modelado

Se creó una partición estratificada de **70% entrenamiento**, **15% validación** y **15% prueba**. Tamaños: `{'train': 12180, 'validation': 2610, 'test': 2610}`. La estratificación mantiene la proporción de cada letra en las tres particiones; `fig_03_distribucion_splits.png` permite verificarlo visualmente.

El conjunto de validación se usará para seleccionar arquitecturas e hiperparámetros. El conjunto de prueba se reserva para la comparación final de los modelos, evitando fuga de información.

## 4. Confusiones visuales esperadas

Antes de entrenar, se anticipan confusiones entre señas con siluetas similares, especialmente **M/N/S** y **U/V/R**. Esta es una hipótesis de dominio, no una conclusión definitiva: debe contrastarse posteriormente con las matrices de confusión. También conviene inspeccionar errores causados por rotación, distancia a la cámara, iluminación y fondo.

## 5. Archivos generados

- `data/processed/train.csv`, `validation.csv`, `test.csv`: rutas y etiquetas de las particiones.
- `reports/tables/dataset_summary.json`: resumen auditable del análisis.
- `reports/figures/fig_01_distribucion_clases.png`: balance de clases.
- `reports/figures/fig_02_ejemplos_y_variabilidad.png`: ejemplos de cinco letras y variabilidad de una clase.
- `reports/figures/fig_03_distribucion_splits.png`: validación visual de la división estratificada.
