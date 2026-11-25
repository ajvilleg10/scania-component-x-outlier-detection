# Arquitectura del estudio

`src/scania_outliers/` se organiza por responsabilidades: `data` (ingesta, calidad, etiquetas y Silver), `eda` (estadísticas y temporalidad), `preprocessing` (limpieza, imputación y escalado), `features` (semántica y ventanas), `modeling` (modelos, datasets, optimización y entrenadores), `evaluation` (scores, métricas, calibración y contrastes), `reporting` (gráficos e informe), `pipelines` (orquestación y preparación) e `infrastructure` (Spark, huellas y seguimiento). Los scripts de preparación congelada y diagnóstico son auxiliares; la interfaz pública es `scania-outliers` (CLI) o `ScaniaStudy` (API Python). `main.py` es el worker interno de Spark para desarrollo.

## Almacenamiento y artefactos

- Bronze: `TFM_SCANIA/data/raw/`, CSV oficiales inmutables (se conserva la ruta de los datos existentes).
- Silver: `TFM_SCANIA/data/silver/<split>/<fingerprint>/readouts/`, Parquet validado y deduplicado, solamente train/validation durante desarrollo. La huella usa ruta, tamaño y mtime de la fuente y versión de la limpieza; modificar datos preservando tamaño y mtime no está cubierto. `_SUCCESS` y manifiesto señalan escrituras completadas.
- Gold: `experiments/optimized/<study>/cache/<key>/windows/{train,validation}`; caché de ventanas Parquet, acotada, asociada a configuración. Test se transforma por separado en `test_cache` usando metadata congelada y se elimina la caché tras inferencia.
- `01_data_quality/`: resumen del desarrollo; `02_eda/{train,validation,test}/tables,figures` y `02_eda/semantics/`: exploración de población y visualizaciones acotadas. Test EDA se genera únicamente en la evaluación final.
- `preparation_runs/runs/prep_<key>/`: tablas, metadatos, configuración y figuras de preparación; los gráficos antes/después se producen en preparación de referencia y preparación final, no en cada ensayo de Optuna.
- `04_optimization/<model>/`: historia, importancia si es estimable, coordenadas paralelas, slice y ensayos. SQLite y confirmaciones quedan en la raíz del estudio y `confirmation/`.
- `final/<model>/<seed>/`: pesos, histórico, calibración, predicciones, controles, métricas y figuras individuales. Se mantienen juntas las evidencias del mismo ajuste.
- `hypothesis_tests.*`, `hypothesis_decisions.csv`, `paired_bootstrap.json`, `final_metrics_by_seed.csv`: inferencia estadística y métricas comunes. `08_final_report/`: informe HTML, tablas comparativas y figuras.
- `stage_manifests/`: estado, argumentos, duración y error por ejecución. `status` consulta artefactos persistentes. No ejecutar procesos concurrentes del mismo estudio.

## EDA

Estadística distribuida por columna: conteo finito, media, desviación estándar, varianza, extremos, cuantiles aproximados p1/p5/Q1/mediana/Q3/p95/p99, IQR, MAD aproximada, asimetría, curtosis, ceros, faltantes y cardinalidad aproximada. Duplicados completos y por clave, distribución de etiquetas, longitudes y gaps. Histograma y boxplot con extremos visibles para todas las variables numéricas; correlaciones Pearson y Spearman sobre muestra reproducible de hasta 5000 readouts; trayectorias completas acotadas de hasta cuatro vehículos y cuatro variables. Cobertura por ventana y diagnósticos de contadores e histogramas. Los gráficos no autorizan eliminación de extremos. La estadística descriptiva es de población salvo indicación de aproximación o muestra. Las transformaciones se ajustan solo en train de referencia negativa.

## Modelado

`modeling/optimization/protocol.py` verifica los invariantes científicos y delega en `selection.py`, `frozen_plan.py`, `training/final_fit.py` y `evaluation/final_evaluation.py`. El espacio de búsqueda está en `search_space.py`; las estrategias concretas en `modeling/strategies/`; el transporte de datos en `modeling/adapters.py`. Los servicios de preparación, particionado, inferencia y controles sintéticos son independientes. La métrica `average_precision` corresponde a `sklearn.metrics.average_precision_score`, no al área trapezoidal PR. `consolidate` genera automáticamente el informe, `report` permite regenerarlo sin entrenar. Las barras de error de métricas representan desviación entre semillas, los intervalos de contrastes representan bootstrap por vehículo. No se garantiza un resultado favorable de las hipótesis.

## Límites

El entorno Colab debe superar las pruebas Spark/Arrow. Los gráficos de correlación usan muestras, no la población completa; el coste de estadística distribuida y del entrenamiento requiere evaluar los recursos reales. No es un servicio de producción ni necesita un scheduler externo; el CLI y los manifiestos controlan el flujo experimental.

`validate` comprueba archivos y después esquema numérico, referencias, consistencia de etiquetas, claves y separación de vehículos con Spark; registra `01_data_quality/validation.json`. La etapa EDA vuelve a comprobar desarrollo antes de publicar la configuración. El tiempo registrado del ajuste corresponde al proceso actual (si se reanudó desde checkpoint, no es el tiempo acumulado histórico). Para activar CI cuando el proyecto esté en una carpeta interna, colocar `.github/workflows/tests.yml` en la raíz real de GitHub. El ZIP no publica ni activa CI.

## Recursos y procesamiento por volumen

Spark ejecuta ingesta, calidad, estadísticas poblacionales, imputación, escalado robusto, ingeniería temporal y windowing. La cobertura de todos los tamaños y strides se calcula mediante una sola agregación de los conteos por vehículo. Los intervalos temporales tienen histograma poblacional distribuido (hasta 40 bins). Los cuantiles del EDA se estiman con `percentile_approx` (accuracy 1000); el ajuste del escalador mantiene su método original. Solo muestras acotadas a 5000 lecturas (2000 en gráficos de preprocesamiento), trayectorias acotadas y tablas de resultados pequeños llegan a Pandas. No se usan Pandas para entrenar ni para materializar todas las ventanas.

La inferencia usa lotes PyArrow y scores nativos del detector. Cuando el conjunto supera 100000 ventanas, `score_rows` escribe solo cuatro campos escalares por ventana en Parquet temporal local, y `evaluation/spark_scores.py` agrega por vehículo en un proceso Spark separado. Usa percentiles exactos, orden cronológico por `start_idx`, media reciente, recencia exponencial y pendiente sobre el índice normalizado. El umbral de activación es configurable; conjuntos menores conservan NumPy, evitando iniciar una JVM innecesariamente. El archivo temporal se elimina al terminar normalmente o ante excepciones gestionadas. No es un cambio de objetivo ni de score principal. Solo los registros agregados por vehículo llegan a las métricas y al bootstrap.

Configuración inicial prudente para Colab: `local[2]`, 4 GiB de heap para preparación y 2 GiB para el worker de scores. Son valores configurables, no mediciones de consumo ni garantía de rendimiento. La prueba `tests/test_spark_performance.py` comprueba equivalencia de agregaciones y transferencia Arrow/Spark; debe pasar en Colab antes de iniciar los experimentos. No cambiar parámetros o código durante un estudio iniciado.

## Diseño de software y paradigmas

El diseño es multiparadigma: POO para objetos con estado y contratos; composición de funciones y expresiones declarativas Spark para transformaciones; control imperativo para épocas y operaciones de E/S; configuración YAML para la ejecución.

| Patrón | Implementación y responsabilidad |
|---|---|
| Facade | `ScaniaStudy`, API pública de las etapas |
| Command y Pipeline | `StageCommand`, mapa de handlers/dependencias, manifiestos y `ProtocolRequest`; las etapas pesadas se invocan por separado |
| Factory + Strategy | `DetectorFactory`, cuatro estrategias con contrato de búsqueda, ajuste, scoring y persistencia |
| Template Method | `BaseNeuralTrainer.fit` implementa el ciclo común; cada entrenador define optimizadores, época y validación |
| Adapter | `modeling/adapters.py`, Parquet/Arrow → lotes Torch y estadísticas compactas para Isolation Forest |
| Repository | `ArtifactRepository`, escrituras JSON y modelos atómicas en rutas confinadas; el checkpoint de época conserva su mecanismo propio |
| Dependency Injection | El runner de `ScaniaStudy` es inyectable y los entrenadores reciben modelo/configuración |
| Callback | Early stopping en el entrenador, evaluación de pruning mediante callback, checkpoints e informes de Optuna |

No se fuerza herencia en funciones matemáticas ni en las transformaciones Spark. No se añade un framework de orquestación externo ni se obliga a Isolation Forest a implementar épocas. La separación de módulos evita duplicar la lógica de pérdidas y métricas. La CLI requiere una semilla explícita en confirmación, entrenamiento y evaluación para prevenir ejecuciones pesadas involuntarias.
