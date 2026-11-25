# Correspondencia metodología–código

| Decisión | Implementación / evidencia |
|---|---|
| Calidad, escalado sin recorte, ajuste exclusivo en train | `preprocessing/transformations.py`, `PreprocessingWindowingStage`, `preprocessing_metadata.json` |
| Semántica de contadores e histogramas | `features/semantics.py`, `run_development_diagnostics.py`, `development_diagnostics.json`, `config.resolved.yaml` |
| Representaciones y anclaje temporal | `add_counter_features`, `add_histogram_proportions`, `features/windowing.py` |
| Optimización, cobertura, separación de validación | `modeling/optimization/selection.py`, `search_space.py`, `data/partitions.py`, `optuna.sqlite3`, `validation_partitions.json`, `selection_cohort.json` |
| Checkpoints y estabilidad | `modeling/training/checkpoint.py`, `trainer.py`, `detector_trainers.py`, `confirmation/`, `final/` |
| Scores nativos y controles | `positive_control.py`, `model_factory.py`, `modeling/models/outlier_detectors.py` |
| Calibración y score principal | `vehicle_level.py`, `best_f1_threshold`, `fit.json` |
| Inferencia test con metadata congelada | `prepare_frozen_test.py`, `test_vehicle_scores.json`, `test_preparation_manifest.json` |
| Comparación y bootstrap | `evaluation/final_evaluation.py` en modo consolidate, `final_summary.json`, `paired_bootstrap.json`, `final_metrics_by_seed.csv` |

| H1: controles positivos independientes de selección | `synthetic_objective(..., paired=...)`, `hypothesis_h1_controls.json` |
| H2: diferencias de Average Precision | `hypothesis_tests.contrasts`, bootstrap pareado estratificado |
| H3: asociación ordinal de Spearman | `hypothesis_tests.contrasts`, bootstrap por vehículo |
| Holm y decisión de las tres hipótesis | `hypothesis_tests.py`, `hypothesis_tests.csv`, `hypothesis_decisions.csv` |

No hay evidencia empírica nueva de SCANIA hasta la ejecución. Los controles sintéticos son proxies. Los pasos de validación y la filtración de referencia usan etiquetas pero no como target de los detectores. Los umbrales y reglas de admisibilidad son decisiones experimentales y deben declararse como tales. No atribuir resultados al estudio antes de ejecutarlo.

Ver `EXPERIMENTAL_PROTOCOL.md` para el estimando, reglas de decisión y limitaciones.
## Evidencia de ciclo de vida

`eda/report.py` genera tablas poblacionales y gráficos muestrales; `data/silver.py` materializa readouts de desarrollo limpios; `pipelines/study.py` orquesta etapas; `reporting/study_reports.py` genera historia de optimización e informe final. `average_precision` identifica AP de scikit-learn. Los capítulos académicos mantienen los tres objetivos e hipótesis; esta arquitectura se describe en el capítulo metodológico.

El diseño de software aplica Facade, Command/Pipeline, Factory/Strategy, Template Method, Adapter, Repository e inyección de dependencias ligera. Véase `ARCHITECTURE.md`. Las definiciones científicas de H1–H3 y la metodología no cambian.
