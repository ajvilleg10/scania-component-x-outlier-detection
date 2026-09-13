from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from scania_outliers.classical_baselines import evaluate_classical_baselines  # noqa: E402
from scania_outliers.config import load_config  # noqa: E402
from scania_outliers.experiment_tracking import append_metrics_csv, save_json  # noqa: E402
from scania_outliers.model_evaluation import metrics_row  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Entrena y evalua el baseline clasico de deteccion de outliers "
            "(Isolation Forest) sobre las mismas ventanas Parquet ya "
            "preparadas para los modelos de aprendizaje profundo "
            "(experiments/runs/full), para contrastar si el desempeno "
            "cercano al azar reportado en el TFM es especifico del enfoque "
            "de reconstruccion no supervisada o una caracteristica de la "
            "tarea y los datos. Reutiliza la misma seleccion de umbral "
            "(curva Precision-Recall completa sobre validation) y la misma "
            "agregacion a nivel vehiculo (p95_score) que los modelos "
            "principales, para que la comparacion sea directa."
        )
    )
    parser.add_argument("--config", default="config/config.full.yaml")
    parser.add_argument("--seed", type=int, default=None, help="Sobrescribe project.seed del config.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = args.seed if args.seed is not None else config.get("project", {}).get("seed", 42)
    processed_dir = Path(config["paths"]["processed_dir"])
    experiments_dir = Path(config["paths"]["experiments_dir"])

    train_dir = processed_dir / "windows" / "train"
    validation_dir = processed_dir / "windows" / "validation"
    test_dir = processed_dir / "windows" / "test"
    for split_dir in (train_dir, validation_dir, test_dir):
        if not split_dir.exists():
            raise FileNotFoundError(
                f"No se encontraron ventanas en {split_dir}. Corre primero "
                "run_colab_safe.py --run-name full --prepare-only, o ejecuta "
                "este script inmediatamente despues del run full para "
                "reutilizar la cache compartida de ventanas."
            )

    out_dir = experiments_dir / "baselines_summary"
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    print(f"Entrenando baseline clasico (Isolation Forest, seed={seed}) sobre {train_dir} ...")
    results = evaluate_classical_baselines(
        train_dir=train_dir,
        validation_dir=validation_dir,
        test_dir=test_dir,
        seed=seed,
    )

    comparison_csv = out_dir / "tables" / "baseline_comparison.csv"
    if comparison_csv.exists():
        comparison_csv.unlink()

    summary: dict[str, dict] = {}
    for name, payload in results.items():
        metrics = payload["metrics"]
        save_json(metrics, out_dir / "metrics" / f"{name}_test_vehicle_metrics.json")
        append_metrics_csv(metrics_row(name, metrics, split="test", level="vehicle"), comparison_csv)
        summary[name] = {
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "n_samples": metrics["n_samples"],
            "n_outliers": metrics["n_outliers"],
        }

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResultados guardados en: {out_dir}")
    print(
        "\nRecordatorio: estos numeros solo son directamente comparables con "
        "experiments/runs/full si las ventanas en data/processed/windows "
        "en este momento son, en efecto, las del run full (revisa "
        "data/processed/manifests/active_preparation.json antes de confiar "
        "en el resultado)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
