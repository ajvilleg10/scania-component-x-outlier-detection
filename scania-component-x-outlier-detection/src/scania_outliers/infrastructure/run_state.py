from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def raw_source_identity(config):
    paths = config.get("paths", {})
    roots = [Path(paths[k]) for k in ("raw_dir", "raw_dir_alternative") if paths.get(k)]
    result = {}
    for alias, name in config.get("dataset", {}).get("files", {}).items():
        if config.get("execution", {}).get("development_only") and alias.startswith("test_"):
            continue
        for root in roots:
            p = root / name
            if p.is_file():
                st = p.stat()
                result[alias] = [str(p.resolve()), st.st_size, st.st_mtime_ns]
                break
    return result

def preparation_payload(config: dict[str, Any], run_name: str) -> dict[str, Any]:
    execution = config.get("execution", {})
    preprocessing = config.get("preprocessing", {})
    windowing = config.get("windowing", {})
    dataset = config.get("dataset", {})
    return {
        "run_name": run_name,
        "mode": execution.get("mode", "debug"),
        "max_vehicles": execution.get("max_vehicles_debug") if execution.get("mode", "debug") == "debug" else None,
        "debug_min_positive_vehicles": execution.get("debug_min_positive_vehicles", 2),
        "dataset_files": dataset.get("files", {}),
        "binary_reference_target": dataset.get("binary_reference_target", {}),
        "preprocessing": preprocessing,
        "windowing": windowing,
        "dataset": dataset,
        "development_only": execution.get("development_only", False),
        "schema_version": 5,
        "spark": config.get("spark", {}),
        "project_seed": config.get("project", {}).get("seed", 42),
        "raw_sources": raw_source_identity(config),
    }


def preparation_fingerprint(config: dict[str, Any], run_name: str) -> str:
    payload = preparation_payload(config, run_name)
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def active_preparation_path(config: dict[str, Any]) -> Path:
    processed_dir = Path(config.get("paths", {}).get("processed_dir", "data/processed"))
    return processed_dir / "manifests" / "active_preparation.json"


def write_active_preparation(config: dict[str, Any], run_name: str, extra: dict[str, Any] | None = None) -> Path:
    path = active_preparation_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = preparation_payload(config, run_name)
    payload["fingerprint"] = preparation_fingerprint(config, run_name)
    if extra:
        payload.update(extra)
    from scania_outliers.infrastructure.artifact_repository import ArtifactRepository
    ArtifactRepository(path.parent).write(path.name, payload)
    return path


def validate_active_preparation(config: dict[str, Any], run_name: str) -> dict[str, Any]:
    path = active_preparation_path(config)
    if not path.exists():
        raise FileNotFoundError(
            "No existe una preparación activa. Ejecute primero la preparación de desarrollo."
        )
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    expected = preparation_fingerprint(config, run_name)
    if payload.get("run_name") != run_name or payload.get("fingerprint") != expected:
        raise RuntimeError(
            "Las ventanas activas no corresponden a esta ejecución. "
            f"Esperado run={run_name}, fingerprint={expected}; "
            f"activo run={payload.get('run_name')}, fingerprint={payload.get('fingerprint')}. "
            "Ejecute la preparación de desarrollo antes de entrenar/evaluar."
        )
    return payload
