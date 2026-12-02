# SCANIA Component X — Guía de ejecución en Google Colab

**Versión 5.1.1:** si ya existe un estudio de 5.1.0, consulte primero [actualización y migración](ACTUALIZACION_5_1_1.md).

El punto de entrada público es `scania-outliers`, instalado por el propio paquete. No es necesario definir una función `run`, utilizar `subprocess` en Colab ni construir argumentos manualmente. La API Python `ScaniaStudy` es opcional. Se recomienda la CLI porque cada comando ejecuta un proceso independiente y libera sus recursos al terminar.

## 1. Preparación

Publica manualmente el contenido del ZIP en tu repositorio. **Esta entrega no modifica GitHub.** Sustituye el directorio antiguo completo para no conservar archivos eliminados. En los ejemplos se utiliza la rama `tfm-study-final`; cámbiala si publicas en otra. En Colab activa GPU para los detectores neuronales (Isolation Forest puede usar CPU). Ejecuta las siguientes celdas por separado; no uses «Ejecutar todo».

### Montar Drive y configurar Java

```python
from google.colab import drive
drive.mount('/content/drive')

!nvidia-smi
!apt-get update -qq
!apt-get install -y -qq openjdk-17-jdk-headless

import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'
```

### Clonar el repositorio

```python
%cd /content
!git clone --branch tfm-study-final https://github.com/ajvilleg10/scania-component-x-outlier-detection.git scania-repo
```

Si ya existe `/content/scania-repo`, no vuelvas a clonarlo; verifica que el checkout sea el commit del estudio. No cambies de commit una vez iniciado el experimento.

```python
from pathlib import Path
repo = Path('/content/scania-repo')
project = repo if (repo/'pyproject.toml').is_file() else repo/'scania-component-x-outlier-detection'
assert (project/'pyproject.toml').is_file(), 'Revisa la estructura del repositorio publicado'
%cd {project}
!git rev-parse HEAD
```

### Instalar y validar dependencias

```python
!pip install -q -r requirements.txt
!pip install -q -e .
!scania-outliers --help
```

```python
!python -m pytest -o addopts= -q -rs
```

La suite completa incluye integración sintética CSV → Spark → Parquet → modelos y preparación congelada de test, además de pruebas de agregación Spark/NumPy. Las pruebas de Spark/Arrow que no pudieron ejecutarse localmente deben pasar en Colab. Si alguna falla o se omite, detén el flujo antes de entrenar. Si necesitas aislar las pruebas:

```python
!python -m pytest tests/test_pipeline_integration.py tests/test_spark_performance.py tests/test_robust_preprocessing.py -o addopts= -q -rs
```

Si el ejecutable no aparece en PATH tras la instalación, usa el equivalente `python -m scania_outliers <subcomando>` desde el directorio del proyecto.

## 2. Configuración centralizada

El archivo `config/config.study.yaml` define el nombre de estudio `scania_final_optimized`, rutas de Drive, recursos de Spark, hiperparámetros y presupuesto de ejecución. No hace falta pasar `--config` ni `--study` en cada comando si utilizas esos valores. Un nombre de estudio diferente se indica mediante `--study NOMBRE` **en todos** los comandos relacionados, o editando el YAML antes del EDA.

| Presupuesto | Valor predeterminado |
|---|---:|
| Trials por detector | 24 |
| Épocas de tuning | 30 |
| Épocas de confirmación | 50 |
| Épocas finales máximas | 100 |
| Réplicas bootstrap | 1000 |
| Épocas smoke | 2 |
| Semillas | 42, 123, 2026 |

Configura el estudio antes de iniciarlo; no edites `config.resolved.yaml` ni el código durante el estudio. Si el experimento ya estaba iniciado bajo otro código, crea un nombre nuevo. El nombre por defecto de esta entrega es independiente del de las ejecuciones anteriores. El protocolo valida identidades de datos, código y configuración; no reutilices resultados incompatibles.

## 3. Ingesta y análisis

La ingesta es idempotente si los archivos requeridos ya se encuentran en las rutas configuradas. Si faltan, intenta obtenerlos mediante KaggleHub. Si Kaggle requiere autenticación, hazla desde tu entorno sin almacenar credenciales en el repositorio.

```python
!scania-outliers ingest
```

```python
!scania-outliers validate
```

```python
!scania-outliers eda
```

El EDA genera estadísticas poblacionales distribuidas, tablas y gráficos acotados para train y validation. También publica la configuración resuelta. La preparación de referencia es recomendable para inspeccionar las transformaciones; el optimizador genera y reutiliza automáticamente las ventanas de cada candidato.

```python
!scania-outliers prepare
```

## 4. Smoke test — uno por detector

Selecciona el modelo de la sesión. Los valores permitidos son `lstm_autoencoder`, `usad`, `anomaly_transformer` e `isolation_forest`. Cada llamada es un proceso independiente. Para repetirla con otro detector cambia únicamente `MODEL`.

```python
MODEL = 'lstm_autoencoder'
SEED = 42  # 42, 123 o 2026
```

```python
!scania-outliers smoke --model $MODEL
```

El smoke usa hasta 500 vehículos por partición, ventana 10, stride 5, batch 64, dos épocas y semilla 42. Es una prueba técnica independiente; no accede a los datos de test ni aporta evidencia para las hipótesis. Repite para los cuatro detectores.

## 5. Optimización por modelo

```python
!scania-outliers tune --model $MODEL
```

Si no puedes ejecutar 24 trials en una sesión, usa presupuestos acumulativos (no aditivos):

```python
!scania-outliers tune --model $MODEL --trials 6
```

En sesiones posteriores usa `--trials 12`, `--trials 18` y finalmente `--trials 24`. No repitas el comando completo si ya completaste el presupuesto. Mantén 30 épocas de tuning. Los intentos fallidos o interrumpidos no consumen el presupuesto válido; se registran en SQLite y no se reanuda exactamente el optimizador interno de un trial interrumpido. Ejecuta un modelo por proceso y termina los cuatro estudios de tuning antes de congelar.

## 6. Confirmación por modelo y semilla

Para cada modelo ejecuta las tres semillas, una celda y un proceso por combinación. Se confirman hasta dos configuraciones finalistas con un máximo de 50 épocas.

```python
!scania-outliers confirm --model $MODEL --seed 42
```

```python
!scania-outliers confirm --model $MODEL --seed 123
```

```python
!scania-outliers confirm --model $MODEL --seed 2026
```

Las tres semillas no son observaciones independientes para el bootstrap. Son repeticiones del procedimiento experimental.

## 7. Congelación individual y global

Después de confirmar las tres semillas de un detector, puede ejecutar `!scania-outliers freeze --model=$MODEL` y sus tres `fit` sin esperar a los demás. Para el freeze global, complete las confirmaciones de los cuatro detectores:

```python
!scania-outliers status
!scania-outliers freeze
```

No se entrenan modelos en esta fase. Se guardan configuraciones, semillas y reglas estadísticas en `frozen.json`. No se permiten cambios de selección después de congelar.

## 8. Entrenamiento definitivo y calibración

Selecciona `MODEL` y ejecuta las semillas separadamente:

```python
!scania-outliers fit --model $MODEL --seed 42
```

```python
!scania-outliers fit --model $MODEL --seed 123
```

```python
!scania-outliers fit --model $MODEL --seed 2026
```

Repite para los cuatro detectores (12 ajustes). Los modelos neuronales usan early stopping y checkpoints por época. Si Colab se interrumpe, relanza exactamente la misma combinación y configuración. Isolation Forest no tiene épocas ni optimizador neuronal. Todos los umbrales se calibran con la partición correspondiente de validation.

## 9. Evaluación sobre test

Solo después del freeze global y de terminar los 12 ajustes definitivos, ejecuta las 12 inferencias en procesos independientes:

```python
!scania-outliers evaluate --model $MODEL --seed 42
```

```python
!scania-outliers evaluate --model $MODEL --seed 123
```

```python
!scania-outliers evaluate --model $MODEL --seed 2026
```

Repite para los cuatro modelos. Se reutiliza exactamente el preprocesamiento congelado, sin ajustar parámetros sobre test. La partición test fue consultada antes de fijar el protocolo de investigación, por lo que no es un holdout históricamente ciego; no se usa para seleccionar configuraciones en este estudio.

## 10. Consolidación, informe y seguimiento

Cuando hayan terminado las doce evaluaciones:

```python
!scania-outliers consolidate
```

Calcula los contrastes H1, H2 y H3, Holm, intervalos bootstrap por vehículo, métricas sobre cohorte común e informe HTML. No vuelve a entrenar. Para regenerar exclusivamente el informe:

```python
!scania-outliers report
```

En cualquier momento:

```python
!scania-outliers status
```

Los resultados se guardan en `/content/drive/MyDrive/TFM_SCANIA/experiments/optimized/scania_final_optimized`. El informe está en `08_final_report/report.html`, junto con tablas y figuras. Consulta las métricas pequeñas sin cargar las series originales a Pandas:

```python
import pandas as pd
from pathlib import Path
ROOT = Path('/content/drive/MyDrive/TFM_SCANIA/experiments/optimized/scania_final_optimized')
display(pd.read_csv(ROOT/'final_metrics_by_seed.csv'))
display(pd.read_csv(ROOT/'hypothesis_decisions.csv'))
```

No ejecutes procesos concurrentes del mismo estudio. Los checkpoints y la base Optuna están en Drive. Si un comando falla, revisa su salida y `stage_manifests/` antes de avanzar. Un archivo `fit.json` o `individual_metrics.json` señala la finalización correspondiente. Los resultados de `status` son un inventario de artefactos; el protocolo comprueba su compatibilidad cuando se ejecutan las fases.

## 11. Recursos y API opcional

Spark utiliza inicialmente `local[2]`, 4 GiB de heap para preparación y 2 GiB en el worker de agregación de scores. Por encima de 100000 ventanas se generan scores escalares por lotes y se agregan por vehículo mediante Spark SQL, desde Parquet temporal local. Pandas se limita a muestras acotadas y reportes. No se ha medido el rendimiento con SCANIA real.

La API Python del paquete también es válida, pero para Colab es preferible la CLI por aislamiento de recursos:

```python
from scania_outliers import ScaniaStudy
study = ScaniaStudy()
study.status()
# study.tune(model='lstm_autoencoder')
```

Los cinco notebooks del repositorio permiten ejecutar el flujo y revisar artefactos. El notebook `00_setup_and_execution.ipynb` contiene los comandos directos, sin funciones auxiliares. Los demás notebooks solo consultan resultados.

## Recuperación de fallos

Consulte [RECUPERACION_EJECUCIONES.md](RECUPERACION_EJECUCIONES.md).
