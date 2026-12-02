# Recuperación de ejecuciones interrumpidas

Ejecute un comando por sesión/proceso para un mismo estudio; no ejecute escritores concurrentes. Los comandos siguen siendo los mismos.

```bash
scania-outliers status
scania-outliers eda
scania-outliers tune --model lstm_autoencoder
scania-outliers fit --model lstm_autoencoder --seed 42
scania-outliers evaluate --model lstm_autoencoder --seed 42
```

En Colab, anteponga `!`. Repita únicamente la etapa fallida con los mismos argumentos y el mismo estudio. Consulte `stage_states` en la salida de `status`: `failed` registra la excepción, `interrupted` una interrupción capturada, `unconfirmed_running` un manifiesto running sin confirmación de finalización (puede estar activo o haber sido interrumpido abruptamente), `complete` una ejecución que retornó correctamente, `cached` reutilización explícita. `previous_state` conserva el estado inmediatamente anterior. Los indicadores de artefactos no constituyen por sí solos una prueba de integridad científica.

Optuna cuenta COMPLETE y PRUNED en el presupuesto; FAIL no cuenta. Los RUNNING abandonados se convierten en FAIL al retomar el estudio. Si después de los nuevos intentos falta presupuesto válido, el comando falla explícitamente: corrija la causa y repita. Un trial interrumpido no reanuda su optimizador. Los checkpoints neuronales compatibles sí permiten continuar desde una época guardada.

EDA comprueba los principales CSV y PNG y todos los grupos de histogramas y boxplots. La preparación comprueba metadatos y marcadores Spark `_SUCCESS` con archivos Parquet. La evaluación recupera los scores existentes y vuelve a generar métricas y figuras individuales. Estos controles no son una auditoría criptográfica de todos los archivos ni permiten garantizar ausencia de corrupción interna.

## Compatibilidad con estudios existentes

El protocolo conserva el control estricto de identidad. Para el caso exacto de 5.1.0 sin freeze ni test, use la migración explícita descrita en ACTUALIZACION_5_1_1.md. Si se rechaza, no edite hashes ni borre artefactos. Después de abrir test no se permite reentrenar modelos faltantes retrospectivamente.

```python
!scania-outliers status --study scania_recovery
!scania-outliers eda --study scania_recovery
!scania-outliers tune --study scania_recovery --model lstm_autoencoder
```

Mantenga `--study scania_recovery` en todas las etapas si elige ese nombre. También puede establecerlo en config/config.study.yaml antes de comenzar.

## Pruebas

61 superadas, 4 omitidas, 0 fallidas en la comprobación local. Las cuatro omitidas requieren Spark/PyArrow; comprobar en Colab con `python -m pytest -o addopts= -q -rs`. Las nuevas pruebas simulan fallo, recuperación, EDA parcial y estado no confirmado. No se ha ejecutado el dataset real.
