# Validación de la entrega

## Pruebas ejecutadas

- Suite local final: **58 pruebas superadas, 0 fallidas, 4 omitidas** (4 avisos no fatales de visualización de Optuna/Matplotlib). Comando: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m pytest -o addopts= -q -rs`.
- Compilación Python de `src`, `scripts`, `tests` y worker `main.py`: correcta.
- Instalación editable local sin descarga de dependencias (`pip install --no-deps --no-build-isolation -e .`): correcta. Se ejecutaron los comandos instalados `scania-outliers --help` y `scania-outliers status`. También se comprobó `python -m scania_outliers`.
- Los nuevos tests de arquitectura verifican la fachada, el routing, las etapas dependientes, el contrato de estrategias, la persistencia atómica, el confinamiento de rutas y la equivalencia de scores al guardar y cargar los cuatro modelos.
- Prueba de regresión independiente respecto a la implementación de partida: 24 ventanas sintéticas de 10 pasos y 3 canales, semilla 42, CPU, dos épocas para redes y muestra idéntica para Isolation Forest. Se obtuvieron parámetros sugeridos, scores, pasos del optimizador y, donde aplican, pérdidas por época y mejor época **exactamente iguales** para LSTM Autoencoder, USAD, Anomaly Transformer e Isolation Forest. Se utilizaron procesos separados para evitar compartir estado de módulos. Esto no sustituye la comprobación Spark/Arrow ni demuestra equivalencia en todo hardware/dataset.
- Los cinco notebooks se validaron con nbformat; el notebook de ejecución usa subcomandos nativos sin función auxiliar.

## Validaciones pendientes

No están instalados PySpark ni PyArrow en el entorno de comprobación. Las cuatro pruebas omitidas son la integración CSV/Parquet/modelado, las transformaciones robustas Spark, la equivalencia Spark/NumPy y el recorrido Arrow/Spark de scores. Deben ejecutarse en Colab con las dependencias completas y Java, y no deben quedar omitidas. No se ha ejecutado el estudio completo ni medido rendimiento o memoria con SCANIA real.

La refactorización organiza los mismos algoritmos en servicios, estrategias y un ciclo común de entrenamiento. Conserva los cuatro detectores, objetivos e hipótesis, separación train/validation/test, preprocesamiento sin recorte y protocolo estadístico. No se introdujeron resultados científicos. El nombre de estudio predeterminado `scania_final` evita mezclar artefactos con otros códigos. Los tests comprueban la interfaz local, no una sesión remota de Colab.

No se ha publicado ni modificado GitHub.
