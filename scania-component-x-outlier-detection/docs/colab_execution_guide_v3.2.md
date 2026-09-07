# Guía de ejecución en Colab v3.2.0

Scoring calibrado por variable, `p95_score` y winsorización (v3.1.0); estudio
de curva de aprendizaje para la hipótesis específica 1 (v3.2.0). No se
ejecutan `debug_050`, `debug_100` ni `debug_200` — la justificación
metodológica completa está en el `README.md`, sección 7.

Secuencia definitiva:

```text
0. Actualizar el repo de GitHub (solo si hiciste cambios locales al código)
1. Entorno (GPU, Java 17, Drive, clone, install)
2. debug_025 — prueba de humo del código
3. Estudio de curva de aprendizaje (hipótesis 1)
4. full — resultado experimental principal
5. Consolidación final (study-summary + learning-curve-summary)
```

---

## 0. Antes de todo: actualizar el repositorio

El `git clone` del paso 1 trae lo que esté en tu GitHub. Si hiciste cambios
locales al código y todavía no los subiste, hazlo antes de continuar:

```bash
git add -A && git commit -m "actualización" && git push
```

Si te saltas esto, el clone de Colab va a traer código desactualizado sin que
te des cuenta.

## 1. Entorno de ejecución

```python
!nvidia-smi
!free -h
```

```python
!apt-get update -qq
!apt-get install -y openjdk-17-jdk-headless -qq

import os
os.environ["JAVA_HOME"] = "/usr/lib/jvm/java-17-openjdk-amd64"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "/bin:" + os.environ["PATH"]

!java -version
```

```python
from google.colab import drive
drive.mount("/content/drive")
```

```python
%cd /content
!rm -rf /content/scania-component-x-outlier-detection
!git clone https://github.com/TU_USUARIO/scania-component-x-outlier-detection.git
%cd /content/scania-component-x-outlier-detection
!ls -lah
```

```python
!pip install -q -r requirements.txt
```

```python
import torch, pyspark, pyarrow
print("PyTorch:", torch.__version__)
print("CUDA disponible:", torch.cuda.is_available())
print("PySpark:", pyspark.__version__)
print("PyArrow:", pyarrow.__version__)
```

```python
!python scripts/check_environment.py --config config/config.colab.yaml
```

```python
!pytest -q
```

Deberían pasar 24 tests.

## 2. `debug_025` — prueba de humo del código

```python
!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --prepare-only
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --model lstm_autoencoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --model cnn_lstm_autoencoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --model transformer_encoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --compare-only

!python scripts/run_colab_safe.py \
  --config config/config.colab.yaml \
  --mode debug \
  --run-name debug_025 \
  --report-only
```

Verificación rápida — deben aparecer `feature_error_scale.json` por modelo y
columnas `clip_low`/`clip_high` en la tabla de preprocesamiento:

```python
!find /content/drive/MyDrive/TFM_SCANIA/experiments/runs/debug_025 -name "feature_error_scale.json"
!cat /content/drive/MyDrive/TFM_SCANIA/experiments/runs/debug_025/tables/preprocessing/train_fitted_parameters.csv | head -5
```

Si esto corrió limpio de punta a punta, el código está validado. Continúa.

## 3. Estudio de curva de aprendizaje (hipótesis específica 1)

```python
!python scripts/run_learning_curve.py \
  --config config/config.full.yaml \
  --sizes 25,50,100,200 \
  --n-seeds 3 \
  --model lstm_autoencoder
```

Son 12 combinaciones (4 tamaños × 3 semillas); cada una tarda segundos a
minutos de entrenamiento. Corre prepare→train→evaluate→report por cada una,
igual que un run normal, solo que automatizado en un solo comando.

No consolides todavía — el resumen final necesita que `full` (paso 4) también
esté listo, porque sirve de ancla en el extremo de la curva.

## 4. `full` — resultado experimental principal

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --prepare-only
```

Esta fase puede tardar bastante más que las anteriores. Déjala terminar.

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --model lstm_autoencoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --model cnn_lstm_autoencoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --model transformer_encoder
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --compare-only

!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --mode full \
  --run-name full \
  --report-only
```

## 5. Consolidación final

```python
!python scripts/build_learning_curve_summary.py --config config/config.full.yaml
```

```python
!python scripts/run_colab_safe.py \
  --config config/config.full.yaml \
  --study-summary
```

(esto último solo va a encontrar `debug_025` y `full` en `experiments/runs/` —
es justo lo esperado, ver README sección 7).

```python
!find /content/drive/MyDrive/TFM_SCANIA/experiments/learning_curve_summary -type f | sort
!find /content/drive/MyDrive/TFM_SCANIA/experiments/study_summary -type f | sort
!find /content/drive/MyDrive/TFM_SCANIA/experiments/runs/full/figures -type f | sort
```

## Reglas generales de ejecución

- Un modelo a la vez, nunca `--model all` en train/evaluate.
- `--prepare-only` una vez por `--run-name` (o de nuevo si cambiaste de
  `run-name` y necesitas volver a uno anterior — regenera la caché
  compartida de ventanas).
- Si Colab se desconecta: el código en `/content` desaparece, lo de Drive
  permanece. Repite el entorno (paso 1) y continúa exactamente en el comando
  donde ibas — no repitas `--prepare-only` si la ventana activa sigue
  perteneciendo al mismo `run-name`.
- `--train-only` / `--evaluate-only` son solo para recuperación puntual, no
  para el flujo normal.

## Estructura final esperada en Drive

```text
TFM_SCANIA/
├── data/
│   ├── raw/                          9 CSV originales
│   └── processed/
│       ├── windows/                  caché compartida (última preparación)
│       ├── metadata/
│       └── manifests/
├── experiments/
│   ├── runs/
│   │   ├── debug_025/
│   │   ├── learning_curve_n025_s1/ ... learning_curve_n200_s3/   (12 carpetas)
│   │   └── full/
│   ├── study_summary/                debug_025 + full
│   └── learning_curve_summary/       tabla + 4 figuras
└── doc/                               tu documento de tesis, sin tocar
```