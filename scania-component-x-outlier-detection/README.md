# Actualización 5.1.1 — estabilidad y continuidad experimental

**Si ya ejecutó LSTM con 5.1.0, no cree otro estudio.** Consulte [la guía de actualización y migración](docs/ACTUALIZACION_5_1_1.md) antes de continuar. Se mantienen las [optimizaciones de memoria de 5.1.0](docs/OPTIMIZACION_MEMORIA_COLAB.md).

# SCANIA Component X — Detección de outliers

Proyecto reproducible de Big Data y Ciencia de Datos con PySpark, Parquet, PyTorch, scikit-learn y Optuna. Incluye EDA distribuido, preparación sin recorte, cuatro detectores y tres contrastes estadísticos por vehículo.

## Ejecución

```bash
pip install -r requirements.txt
pip install -e .
python -m pytest -q -rs
scania-outliers validate
scania-outliers eda
scania-outliers smoke --model lstm_autoencoder
scania-outliers status
```

Continuar con `tune`, `confirm`, `freeze`, `fit`, `evaluate`, `consolidate`, `report`. Las etapas de modelado requieren un modelo por proceso; confirmación, entrenamiento e inferencia requieren una semilla explícita (`--seed 42`, `123` o `2026`). La CLI utiliza subcomandos y presupuestos definidos en YAML; no necesita funciones auxiliares. También está disponible `python -m scania_outliers` y la fachada Python `from scania_outliers import ScaniaStudy`. El comando `prepare` es una preparación de referencia opcional, pues cada ensayo prepara automáticamente su configuración. No se incluyen los datos originales ni resultados inventados.

- [Arquitectura y artefactos](docs/ARCHITECTURE.md)
- [Guía Colab](docs/GUIA_EJECUCION_COLAB.md)
- [Protocolo científico](docs/EXPERIMENTAL_PROTOCOL.md)
- [Capítulos 1–5](docs/TFM_CAPITULOS_1_A_5.md)

La partición oficial test fue consultada antes de fijar el protocolo: no constituye un holdout históricamente ciego.

## Recursos

PySpark para datos masivos; PyArrow y PyTorch para lectura por lotes y entrenamiento; Pandas solo para muestras acotadas y resultados pequeños. El worker de agregación Spark se activa por volumen de ventanas. Consultar `performance` en los YAML y las pruebas de integración descritas en `docs/VALIDACION_ENTREGA.md`.
