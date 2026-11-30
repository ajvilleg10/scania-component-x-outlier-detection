# SCANIA 5.1.0 — optimización de memoria y E/S

Reinicie la sesión de Colab, active GPU, monte Drive y coloque SCANIA_OPTIMIZADO.zip en MyDrive. No descomprima encima de un checkout anterior.

```python
from google.colab import drive
drive.mount('/content/drive')
!apt-get install -y -qq openjdk-17-jdk-headless
import os
os.environ['JAVA_HOME'] = '/usr/lib/jvm/java-17-openjdk-amd64'
os.environ['SPARK_LOCAL_IP'] = '127.0.0.1'
!free -h
!df -h /content
!nvidia-smi
!unzip -q /content/drive/MyDrive/SCANIA_OPTIMIZADO.zip -d /content/scania_optimized
%cd /content/scania_optimized/scania-component-x-outlier-detection
!pip install -q -r requirements.txt
!pip install -q -e .
!python -m pytest -o addopts= -q -rs
```

Con al menos ~12 GB RAM total y memoria disponible suficiente: local[2], JVM 6g, 64 particiones. Si la sesión tiene menos RAM, ajuste el YAML antes de EDA (por ejemplo 4g y local[1], 64 o 128 particiones); con RAM alta puede evaluar 8g. No modifique el YAML durante un estudio iniciado. Asegure espacio suficiente en disco local para shuffle y salida de un split, y en Drive para cachés persistentes. No se garantiza ausencia de OOM con cualquier capacidad.

Nuevo estudio predeterminado: `scania_final_optimized`. Se conserva intacto `scania_final`. No copie su identidad ni su base Optuna. Se reutilizan CSV de origen y Silver compatible. El EDA genera una nueva configuración resuelta.

```python
!scania-outliers validate
!scania-outliers eda
MODEL = 'lstm_autoencoder'
!scania-outliers smoke --model=$MODEL
!scania-outliers tune --model=$MODEL
```

Ejecute las celdas por separado. Tune no acepta SEED: el protocolo fija su semilla. Si falla, consulte `!scania-outliers status`, corrija el origen y repita bajo el mismo código/configuración. No ejecute escritores concurrentes. No necesita preparar manualmente antes de tune.

## Cambios de ingeniería
- Spark: 64 particiones antes de expandir las ventanas; sin shuffle posterior de tensores solapados ni persistencia de todas las ventanas; AQE sin coalescencia durante escritura; bloques Parquet de 16 MiB, páginas de 256 KiB, shuffle local. JVM 6g y dos tareas concurrentes.
- Características: persistencia DISK_ONLY, cuantiles en grupos de 32 columnas con la misma tolerancia y probabilidades; materialización de características antes de liberar caché. Hasta cuatro representaciones, con identidad de código, datos, configuración y semántica. La longitud/stride no invalida características full. El perfil técnico conserva longitud en la identidad por elegibilidad. Informes detallados finales en su propia ejecución.
- Ventanas: estadísticas después de escritura; float32 y ventana final anclada conservados. Publicación en Drive desde disco local con marcador de éxito al final. Dos entradas de caché de ventanas por estudio.
- Entrenamiento: conversión vectorizada Arrow a NumPy; espejo local de una preparación por estudio si hay espacio (reserva de 8 GiB al copiar), si no lectura directa de Drive. No se reduce población ni espacio de búsqueda. El orden físico de lotes y aproximaciones de cuantiles pueden diferir, de ahí el nuevo estudio.
- Test congelado utiliza el nuevo escritor, sin reajustar parámetros. Hipótesis, modelos, métricas, presupuestos y protocolo estadístico se mantienen.

No se ha ejecutado SCANIA real ni se han medido aceleración o consumo real. Las pruebas Spark/PyArrow omitidas localmente deben ejecutarse en Colab antes del smoke test. Si se agota RAM o disco, diagnostique antes de reintentar. No elimine resultados válidos.

## Verificación de entrega
63 pruebas superadas, 6 omitidas por dependencias PySpark/PyArrow no instaladas, 0 fallidas. Se añadieron pruebas de caché incompleta, orden de cuantiles agrupados, conversión Arrow de lotes con offset y equivalencia de ventanas escritas. Las dos últimas están entre las omitidas. Compilación Python y JSON de notebooks correctos. La prueba real de integración sigue pendiente.
