# SCANIA 5.1.1 — Actualización sin reiniciar el estudio

## 1. Mantener el estudio anterior

Esta actualización parte de SCANIA_OPTIMIZADO.zip (5.1.0), identidad de código `40481312e505ea687a34`. Está orientada al caso en el que LSTM ya tiene tuning/confirmaciones y USAD falló antes de terminar tune, sin freeze global ni acceso final a test. Se conserva `scania_final_optimized`, los CSV, Silver, EDA, cachés compatibles y los ensayos/confirmaciones existentes. No editar `config.resolved.yaml`, `study_identity.json`, SQLite ni los presupuestos. El campo `project.version` del YAML de datos se conserva intencionadamente para mantener la compatibilidad de la preparación; la versión del paquete Python sí es 5.1.1.

## 2. Instalación desde ZIP en Colab

Detener todos los procesos anteriores. Reiniciar el entorno. Subir SCANIA_ESTABLE.zip a MyDrive. No borrar el estudio de Drive. No ejecutar dos escritores simultáneos. Mantener las rutas y el mismo estudio.

```python
from google.colab import drive
drive.mount('/content/drive')
!apt-get install -y -qq openjdk-17-jdk-headless
import os
os.environ['JAVA_HOME']='/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['SPARK_LOCAL_IP']='127.0.0.1'
!unzip -q /content/drive/MyDrive/SCANIA_ESTABLE.zip -d /content/scania_stable
%cd /content/scania_stable/scania-component-x-outlier-detection
!pip install -q -r requirements.txt
!pip install -q -e .
!python -c "import scania_outliers as s; print(s.__version__, s.__file__)"
!python -m pytest -o addopts= -q -rs
```

La versión debe ser 5.1.1 y la ruta debe corresponder al nuevo directorio. No ejecutar el código antiguo desde otra instalación editable. Verificar las pruebas Spark/PyArrow en Colab. Si el ZIP se extrae en una carpeta ya existente, usar una carpeta de código nueva para evitar archivos residuales.

## 3. Migración explícita (una sola vez)

```python
!scania-outliers migrate
!scania-outliers status
```

La migración verifica la identidad exacta de 5.1.0, configuración resuelta, particiones y las huellas disponibles de las fuentes (ruta, tamaño, mtime). Contrasta objetivos completos y registros de mejores trials con SQLite. Conserva los archivos previos, realiza una copia SQLite consistente y de la identidad original en `migration_backup_v510`, y registra `migration_v510_v511.json` antes de actualizar la identidad. No cambia los ensayos, confirmaciones ni pesos. Si la migración se rechaza, detenerse y revisar el mensaje; no forzarla editando archivos. Se rechazan identidades de otras versiones, datos/configuraciones incompatibles, trials RUNNING sin reconciliar, artefactos finales/congelados o checkpoints pendientes de otros modelos. Para este caso se esperan solo trials fallidos de USAD, además del progreso LSTM. Si no existe identidad anterior, no hay nada que migrar.

## 4. Continuar USAD y los demás detectores

Si LSTM tiene `tune` y `confirmed` completos, no repetirlos. Si solo falta una semilla de confirmación, ejecutar esa semilla. Para ahorrar GPU, tampoco repetir ingest, validate, EDA o prepare salvo que una comprobación indique datos incompletos o incompatibles. Tune verifica EDA y prepara automáticamente los candidatos. Realizar smoke de los detectores pendientes si todavía no se han comprobado con esta versión.

```python
MODEL='usad'
!scania-outliers tune --model=$MODEL
```

Los ensayos anteriores de USAD se conservan. COMPLETE y PRUNED cuentan para los 24; FAIL no. Un error de norma no finita, pérdida no finita, scores no finitos, OOM CUDA o OOM JVM explícito se registra y, durante tune, se intenta el siguiente candidato. Máximo 5 fallos consecutivos o 24 fallos nuevos por invocación. No se ocultan errores de datos incompatibles, programación, disco u otros fallos de infraestructura. No es garantía de convergencia; si se agota el límite, revisar los errores antes de volver a lanzar. No alterar el espacio de búsqueda ni el escalado para forzar un resultado.

```python
!scania-outliers confirm --model=$MODEL --seed=42
!scania-outliers confirm --model=$MODEL --seed=123
!scania-outliers confirm --model=$MODEL --seed=2026
!scania-outliers freeze --model=$MODEL
!scania-outliers fit --model=$MODEL --seed=42
!scania-outliers fit --model=$MODEL --seed=123
!scania-outliers fit --model=$MODEL --seed=2026
```

Ejecutar cada comando por separado. Confirm recupera registros ya completos sin recalcular las ventanas; un finalista numéricamente inválido queda registrado como excluido. El ganador exige tres semillas válidas. Si ambos fallan, no se fabrica ganador ni se sustituye automáticamente por una configuración posterior. Los fallos de recursos en confirm/fit requieren recuperar la etapa con recursos suficientes; el plan ya congelado no se modifica. Repetir con `anomaly_transformer` e `isolation_forest`. LSTM puede congelarse y entrenarse ahora si tiene su confirmación completa. Isolation Forest no necesita GPU.

## 5. Evaluación definitiva

Después de confirmar los cuatro detectores:

```python
!scania-outliers freeze
!scania-outliers status
```

Verificar las 12 combinaciones fit completas (cuatro detectores por tres semillas). El freeze global comprueba la identidad de cada plan individual, por lo que no invalida los fits previos. Solo entonces evaluar cada detector y semilla:

```python
!scania-outliers evaluate --model=$MODEL --seed=42
!scania-outliers evaluate --model=$MODEL --seed=123
!scania-outliers evaluate --model=$MODEL --seed=2026
```

Cuando estén las 12 evaluaciones:

```python
!scania-outliers consolidate
!scania-outliers report
```

Consolidate genera también el informe. Report es opcional si ya se generó correctamente.

## 6. Alcance de las correcciones

Se conservan la arquitectura y optimizaciones Spark 5.1.0, los cuatro detectores, el espacio de búsqueda, las pérdidas, el escalado robusto sin winsorización, las semillas y los contrastes. Se añade clipping seguro (para USAD/AT se recupera un desbordamiento de norma float32 solo si los gradientes individuales son finitos), controles finitos de pérdidas, parámetros y scores, gestión de excepciones identificadas, reintentos acotados, freeze individual/global y migración. LSTM mantiene la operación de clipping original para valores válidos; no se requiere repetir resultados compatibles. Las huellas de preparación y checkpoints de LSTM se conservan deliberadamente en esta actualización porque sus transformaciones y operaciones válidas no cambian. No se ha verificado el Drive real ni ejecutado SCANIA completo. Las seis pruebas Spark/Arrow omitidas localmente requieren Colab. No hay garantía de ausencia de OOM o divergencia; las configuraciones inválidas se rechazan en vez de convertirlas en resultados válidos.
