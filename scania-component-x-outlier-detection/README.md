# SCANIA Component X — Detección de outliers temporales multivariados (v3.2.1)

TFM aplicado de mantenimiento predictivo: diseño, implementación y evaluación de tres modelos de aprendizaje profundo (LSTM Autoencoder, CNN-LSTM Autoencoder y Transformer Encoder simplificado) para detectar trayectorias operacionales atípicas potencialmente asociadas a eventos de reparación, sobre el dataset real SCANIA Component X.

## 1. Principios

- Todo el proyecto se apoya en una arquitectura orientada a objetos: `ScaniaOutlierPipeline` orquesta las etapas (`CheckDataStage`, `EDAStage`, `PreprocessingWindowingStage`, `TrainingStage`, `EvaluationStage`, `ComparisonStage`, `ReportingStage`), y `PipelineContext` centraliza configuración, rutas, logging, la sesión de Spark y el `run_name` de cada ejecución.
- La ejecución no depende de notebooks corridos a mano. El punto de entrada real es `main.py`, invocado siempre a través de scripts de orquestación (`scripts/run_colab_safe.py`, `scripts/run_learning_curve.py`) y una configuración centralizada por entorno (`config/config.debug.yaml`, `config/config.full.yaml`, `config/config.colab.yaml`).
- `--run-name` identifica y separa cada experimento. En el flujo vigente (v3.2.1) son: `debug_025` (prueba de humo del pipeline, un único tamaño, no una serie 25→50→100→200), `learning_curve_n{N}_s{seed}` (estudio de suficiencia de datos, hipótesis específica 1) y `full` (resultado experimental principal). Ver sección 7 sobre por qué `debug_050/100/200` ya no forman parte del flujo.
- Cada ejecución genera su propio `run_name`, y bajo ese identificador se guardan manifiestos, metadatos de preprocesamiento, configuraciones de modelo, métricas, predicciones y tablas comparativas — sin mezclar ejecuciones distintas entre sí.

## 2. Entorno de ejecución

| Componente | Uso |
|---|---|
| Google Colab | Entorno de ejecución con GPU para entrenamiento e inferencia. |
| Google Drive | Almacenamiento persistente de datos, ventanas, modelos y resultados. |
| PySpark | Ingesta, EDA, preprocesamiento y construcción de ventanas sin cargar todo en memoria. |
| PyTorch | Definición y entrenamiento de los tres modelos. |
| scikit-learn | Métricas de evaluación y selección de umbral (curva Precision-Recall). |
| main.py + config.*.yaml | Punto de entrada único y configuración reproducible por entorno. |

```bash
pip install -r requirements.txt
```

`requirements.txt`: `kagglehub`, `pyspark>=3.5,<4.0`, `pyarrow>=14.0`, `numpy`, `matplotlib`, `scikit-learn`, `PyYAML`, `torch>=2.1`, `tqdm`, `pytest`, `nbformat`.

## 3. Datos y particiones

El dataset SCANIA Component X llega dividido en train, validation y test oficiales; no se crea ninguna partición adicional ni se recurre a validación cruzada.

| Partición | Rol |
|---|---|
| train | Ajuste de parámetros de preprocesamiento y entrenamiento de los modelos, únicamente con vehículos normales (`filter_normal_training_vehicles`). |
| validation | Control del entrenamiento, selección de hiperparámetros y del umbral de atipicidad. |
| test | Evaluación final exclusivamente; nunca se toca durante el ajuste. |

## 4. Organización de Google Drive

| Ruta en Drive | Contenido |
|---|---|
| `TFM_SCANIA/data/raw` | CSV originales del dataset, descargados una sola vez. |
| `TFM_SCANIA/data/processed/windows` | Ventanas temporales en formato Parquet, particionadas por split. |
| `TFM_SCANIA/data/processed/metadata` | Metadatos de preprocesamiento: columnas seleccionadas, imputación, límites de winsorización, parámetros de escalado. |
| `TFM_SCANIA/data/processed/manifests` | Huella de la preparación activa (`active_preparation.json`); evita entrenar sobre ventanas de otro `run_name`. |
| `TFM_SCANIA/experiments/runs/<run_name>` | Modelos, métricas, predicciones, comparaciones, figuras, tablas y logs de una ejecución concreta. |
| `TFM_SCANIA/experiments/study_summary` | Síntesis entre la prueba de humo (`debug_025`) y el resultado principal (`full`). |
| `TFM_SCANIA/experiments/learning_curve_summary` | Tabla y figuras consolidadas del estudio de curva de aprendizaje. |

No hay carpetas `models/` ni `outputs/` a nivel raíz de `TFM_SCANIA/` — esa estructura pertenecía a una versión anterior del proyecto y ya no la usa ningún script.

## 5. Ingesta, EDA y calidad de datos

`EDAStage` caracteriza archivos y esquemas, cuenta vehículos y registros, calcula nulos, duplicados y variables constantes, y analiza la longitud e irregularidad temporal de las trayectorias (gaps entre `time_step` consecutivos dentro de cada vehículo).

## 6. Preprocesamiento sin fuga de información

`PreprocessingWindowingStage` ajusta todos los parámetros únicamente con train:

| Paso | Ajuste con train | Aplicación a validation/test |
|---|---|---|
| Selección de variables | Exclusión de identificadores, texto y columnas con demasiados nulos. | Se aplican las mismas columnas seleccionadas. |
| Imputación | Mediana por variable. | Se imputa con los valores aprendidos en train. |
| Winsorización | Percentiles p1/p99 por variable. | Se recorta al mismo rango antes de estandarizar. |
| Estandarización | Media y desviación estándar (sobre los valores ya winsorizados). | Se transforma con el mismo escalador. |
| Ventanas temporales | `window_size=30`, `stride=5`, respetando el orden cronológico por vehículo. | Igual construcción, sin mezclar vehículos. |

La winsorización (`preprocessing.winsorize`, activa por defecto) es la corrección introducida en la v3.1.0: evita que picos puntuales de sensor distorsionen tanto el escalado como, más adelante, el error de reconstrucción.

## 7. Por qué `debug_025` no se repite en más tamaños

Versiones anteriores de este proyecto incluían una progresión `debug_025 → debug_050 → debug_100 → debug_200` antes de comprometerse a la ejecución `full`. Esa progresión ya no forma parte del flujo recomendado, por dos razones metodológicas concretas:

1. Esos tamaños intermedios usaban una única muestra determinista de vehículos por tamaño (siempre los mismos, vía `orderBy().limit()`) y, además, reducían validation y test al mismo tamaño reducido que train, mezclando en una sola cifra dos causas distintas de variación. Nunca constituyeron, en rigor, evidencia válida para responder ninguna hipótesis del TFM: solo confirmaban que el pipeline no se rompe al escalar.
2. La corrección introducida en la v3.1.0 (winsorización y calibración del score por variable) actúa exclusivamente sobre la matemática de preprocesamiento y de scoring, no sobre la capa de lectura, particionado o escritura de Spark. Repetir esos tamaños intermedios con el código corregido no validaría, entonces, nada que `debug_025` —el tamaño más económico— no valide ya por sí solo.

`debug_025` se conserva con un propósito distinto: es la prueba de humo del código antes de comprometer horas de GPU en `full` — confirma que Spark, el preprocesamiento winsorizado, la calibración por variable y el entrenamiento de los tres modelos corren de punta a punta sin errores. No se interpreta como resultado, solo como evidencia de ingeniería.

La pregunta que sí importaba para la tesis —si el volumen de datos de entrenamiento es una limitación real— se responde correctamente en la sección 14 (estudio de curva de aprendizaje), diseñada específicamente para corregir los dos problemas señalados arriba: muestreo aleatorio con semilla reproducible, y validation/test siempre completos en todos los puntos de la curva.

## 8. Ejecución final `full`

Resultado experimental principal, con `config/config.full.yaml`. Entrena y evalúa los tres modelos sobre el dataset completo (15.208 vehículos normales de train, 98.864 ventanas).

### 8.1 Consolidación

Después de disponer de los runs `debug_025` y `full`, genere una síntesis transversal:

```bash
python scripts/run_colab_safe.py --config config/config.full.yaml --study-summary
```

## 9. Modelos

Tres modelos de aprendizaje profundo, entrenados de forma no supervisada únicamente con ventanas de vehículos normales:

| Modelo | Rol |
|---|---|
| `lstm_autoencoder` | Arquitectura recurrente base. |
| `cnn_lstm_autoencoder` | Híbrida: extracción local de patrones + recurrencia. |
| `transformer_encoder` | Basada en mecanismos de atención, con complejidad controlada. |

## 10. Scoring robusto (calibración por variable)

Corrección introducida en la v3.1.0 tras detectar que una sola variable, por su propia varianza, dominaba el error de reconstrucción agregado:

1. Tras entrenar, se calibra una escala de error "normal" por variable (percentil 90, `outlier_detection.scoring.calibration_percentile`) usando ventanas de train, que son normales por construcción.
2. En validation/test, el error cuadrático de cada variable se normaliza por esa escala calibrada.
3. El score final de la ventana es la **media** de los errores normalizados entre variables (no la mediana: normalizar ya iguala la contribución de cada canal, y promediar preserva sensibilidad a una señal real aunque solo aparezca en un subconjunto de variables).
4. A nivel vehículo, el score principal es **`p95_score`** (`outlier_detection.vehicle_aggregation.primary_score`), no `max_score`: con ventanas solapadas, el máximo por vehículo queda sesgado por cuántas ventanas tiene cada trayectoria, no solo por si hubo o no una reparación.
5. El umbral se selecciona en validation evaluando la **curva Precision-Recall completa** (`sklearn.metrics.precision_recall_curve`), no una rejilla fija — más robusto bajo el fuerte desbalance de clases del dataset (2-3 % de vehículos positivos).

## 10. Protección frente a mezclas de runs

Las ventanas Parquet son una caché compartida (`data/processed/windows/`). Antes de entrenar o evaluar, se valida su huella (`active_preparation.json`) contra la configuración activa. Si las ventanas activas pertenecen a otro `run_name`, el proceso se detiene con un error explícito en vez de entrenar silenciosamente sobre datos que no corresponden. Esto protege, por ejemplo, contra entrenar `learning_curve_n025_s2` sobre ventanas que en realidad corresponden a `learning_curve_n025_s1` — mismo tamaño, semilla distinta, el caso donde más fácil sería no darse cuenta del error.

## 11. Estudio de curva de aprendizaje (hipótesis específica 1)

Complementa a `debug_025`, que solo valida escalabilidad del pipeline y no responde ninguna hipótesis (ver sección 7). El estudio de curva de aprendizaje sí es evidencia para la hipótesis específica 1 (suficiencia de las secuencias preparadas): muestrea aleatoriamente **solo el train**, con varias semillas por tamaño, manteniendo validation/test siempre completos. Ver `docs/learning_curve.md` para el diseño completo.

```bash
python scripts/run_learning_curve.py \
  --config config/config.full.yaml \
  --sizes 25,50,100,200 \
  --n-seeds 3 \
  --model lstm_autoencoder

python scripts/build_learning_curve_summary.py --config config/config.full.yaml
```

Genera `experiments/learning_curve_summary/{tables,figures}/`, incorporando el run `full` como ancla de tamaño completo sin necesidad de recalcularlo.

## 12. Comandos de ejecución (resumen)

```bash
# Validar entorno
python scripts/check_environment.py --config config/config.colab.yaml

# Crear carpetas en Google Drive
python scripts/create_drive_folders.py --config config/config.colab.yaml

# Prueba de humo del pipeline (una sola vez)
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --prepare-only
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --model lstm_autoencoder
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --model cnn_lstm_autoencoder
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --model transformer_encoder
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --compare-only
python scripts/run_colab_safe.py --config config/config.colab.yaml --mode debug --run-name debug_025 --report-only

# Estudio de curva de aprendizaje
python scripts/run_learning_curve.py --config config/config.full.yaml --sizes 25,50,100,200 --n-seeds 3 --model lstm_autoencoder
python scripts/build_learning_curve_summary.py --config config/config.full.yaml

# Ejecución final full
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --prepare-only
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --model lstm_autoencoder
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --model cnn_lstm_autoencoder
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --model transformer_encoder
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --compare-only
python scripts/run_colab_safe.py --config config/config.full.yaml --mode full --run-name full --report-only

# Consolidación final
python scripts/run_colab_safe.py --config config/config.full.yaml --study-summary
```

Reglas invariantes: un modelo a la vez (nunca `--model all` en train/evaluate), `--prepare-only` una vez por `run_name` salvo tras un cambio de código que modifique el preprocesamiento (ver `CHANGELOG_TFM.md`), y `--train-only`/`--evaluate-only` reservados para recuperación puntual tras una desconexión de Colab.

## 13. Tests

```bash
pytest -q
```

28 tests, incluyendo `test_calibrated_scoring.py` (valida en datos sintéticos que la calibración por variable corrige la dominancia de una variable ruidosa), `test_learning_curve_summary.py` (valida el parseo de tamaños/semillas y la agregación de resultados de la curva de aprendizaje) y `test_classical_baselines.py` (valida la extracción de características, el ajuste de Isolation Forest y el flujo de evaluación de punta a punta sobre datos sintéticos).

## 14. Comparación con un baseline clásico de detección de outliers

Complementa la comparación entre los tres modelos de aprendizaje profundo con Isolation Forest -un baseline clásico de detección de outliers, entrenado sobre las mismas ventanas de `experiments/runs/full`- para contrastar si el desempeño cercano al azar reportado en el TFM es específico del enfoque de reconstrucción no supervisada o una característica de la tarea y los datos. Se eligió Isolation Forest por ser la referencia estándar en la literatura de detección de outliers: no requiere ajustar una métrica de distancia (a diferencia de Local Outlier Factor) ni un kernel (a diferencia de One-Class SVM), y escala directamente a todo el conjunto de train sin necesitar una submuestra.

Cada ventana se resume como la media y la desviación estándar de las 105 variables operacionales a lo largo de sus 30 pasos temporales (210 características), ya que Isolation Forest espera un vector plano por muestra, no una secuencia, y se entrena con el conjunto de train completo. La selección de umbral (curva Precision-Recall completa sobre validation) y la agregación a nivel vehículo (`p95_score`) reutilizan exactamente las mismas funciones que ya usan los modelos principales (`outlier_detection.best_f1_threshold`, `vehicle_level.aggregate_vehicle_scores`), para que la comparación sea directa.

```bash
python scripts/run_classical_baselines.py --config config/config.full.yaml
```

Requiere que `data/processed/windows/{train,validation,test}` correspondan al run `full` (revisa `data/processed/manifests/active_preparation.json`; si el último `--prepare-only` fue de otro `run_name`, vuelve a ejecutar el de `full` antes de correr este script). Genera `experiments/baselines_summary/{metrics,tables}/`.

## Estructura del repositorio

```text
scania-component-x-outlier-detection/
├── main.py
├── requirements.txt
├── CHANGELOG_TFM.md
├── config/
│   ├── config.debug.yaml
│   ├── config.full.yaml
│   └── config.colab.yaml
├── scripts/
│   ├── check_environment.py
│   ├── create_drive_folders.py
│   ├── download_kaggle_to_drive.py
│   ├── check_raw_files.py
│   ├── run_colab_safe.py
│   ├── run_learning_curve.py
│   ├── run_classical_baselines.py
│   ├── build_study_summary.py
│   └── build_learning_curve_summary.py
├── src/scania_outliers/
│   ├── pipelines/ (orchestrator.py, context.py, stages.py)
│   ├── preprocessing.py, spark_windowing.py, labels.py
│   ├── models/ (autoencoders.py), model_factory.py
│   ├── training/ (trainer.py)
│   ├── datasets.py, outlier_detection.py, vehicle_level.py
│   ├── model_evaluation.py, visualization.py
│   ├── study_summary.py, learning_curve_summary.py
│   ├── classical_baselines.py
│   ├── run_state.py, config.py, cli.py
├── tests/ (28 tests)
├── notebooks/ (00_run_full_pipeline_colab, 01_exploratory_analysis, 02_visual_results, 03_model_interpretation)
└── docs/
    ├── architecture.md, methodology.md, troubleshooting.md
    ├── learning_curve.md
    ├── colab_execution_guide_v3.2.md
    └── diagrams/
```