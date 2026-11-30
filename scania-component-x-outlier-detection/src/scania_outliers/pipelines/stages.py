from __future__ import annotations

import json
from pathlib import Path
from typing import Any
try:
    from pyspark.sql import functions as F
    from pyspark.storagelevel import StorageLevel
except ImportError:
    F = StorageLevel = None
from scania_outliers.data.ingestion import ScaniaDataLoader
from scania_outliers.data.quality import DataQualityAnalyzer, save_rows_csv
from scania_outliers.infrastructure.experiment_tracking import save_json
from scania_outliers.data.labels import attach_vehicle_labels, filter_normal_training_vehicles, prepare_vehicle_level_labels
from scania_outliers.features.semantics import add_histogram_proportions
from scania_outliers.preprocessing.transformations import (add_delta_time_feature, add_counter_features, clean_trajectory_keys, apply_train_fitted_preprocessing, constant_columns_fast, get_numeric_columns)
from scania_outliers.infrastructure.run_state import active_preparation_path, write_active_preparation
from scania_outliers.features.windowing import SparkWindowBuilder
from scania_outliers.preprocessing.transformations import PreprocessingMetadata
from scania_outliers.infrastructure.parquet_io import parquet_ready, write_parquet_bounded
from scania_outliers.infrastructure.identity import dump, read
from scania_outliers.reporting.visualization import save_preprocessing_feature_summary, save_windows_by_split_plot


class BaseStage:
    def __init__(self, context):
        self.ctx = context
        self.config = context.config
        self.log = context.logger

    @property
    def file_map(self) -> dict[str, str]:
        return self.config.get("dataset", {}).get("files", {})

    @property
    def vehicle_col(self) -> str:
        return self.config.get("dataset", {}).get("vehicle_col", "vehicle_id")

    @property
    def time_col(self) -> str:
        return self.config.get("dataset", {}).get("time_col", "time_step")

    @property
    def label_col(self) -> str:
        return "y_true"

    def loader(self) -> ScaniaDataLoader:
        return ScaniaDataLoader.from_config(self.ctx.get_spark(), self.config)

    def _run_table(self, section: str, filename: str) -> Path:
        return self.ctx.artifact_path("tables", section, filename)

    def _run_figure(self, section: str, filename: str) -> Path:
        return self.ctx.artifact_path("figures", section, filename)


class PreprocessingWindowingStage(BaseStage):
    """Leakage-safe Spark preprocessing and Spark-native window construction."""

    def _max_vehicles(self) -> int | None:
        execution = self.config.get("execution", {})
        if execution.get("mode", "debug") == "debug":
            return int(execution.get("max_vehicles_debug", 25))
        return None

    def _partitions(self) -> int:
        return int(self.config.get("spark", {}).get("shuffle_partitions", 64))

    def _windows_dir(self, split: str) -> Path:
        return self.ctx.paths.processed_dir / "windows" / split

    def _persist(self, df, name: str):
        cached = df.repartition(self._partitions(), self.vehicle_col).persist(StorageLevel.DISK_ONLY)
        n_rows = cached.count()
        self.log.info("%s working rows: %s", name, n_rows)
        return cached

    def _debug_vehicle_ids(self, labels_df, max_vehicles: int | None, normal_only: bool = False):
        """Return deterministic debug vehicle IDs.

        Train is sampled only from normal vehicles. Validation/test use a
        deterministic, approximately distribution-preserving binary stratified
        sample with a small minimum number of positives so tiny debug runs still
        exercise PR/F1/ROC evaluation paths.
        """
        if max_vehicles is None:
            return labels_df.select(self.vehicle_col).distinct()

        if normal_only and "in_study_repair" in labels_df.columns:
            return (
                labels_df
                .where(F.col("in_study_repair").cast("int") == 0)
                .select(self.vehicle_col)
                .distinct()
                .orderBy(self.vehicle_col)
                .limit(max_vehicles)
            )

        prepared = prepare_vehicle_level_labels(labels_df, vehicle_col=self.vehicle_col)
        counts = {int(r["y_true"]): int(r["count"]) for r in prepared.groupBy("y_true").count().collect()}
        n_total = counts.get(0, 0) + counts.get(1, 0)
        if n_total == 0:
            return prepared.select(self.vehicle_col).limit(0)

        positive_ratio = counts.get(1, 0) / n_total
        min_positive = int(self.config.get("execution", {}).get("debug_min_positive_vehicles", 2))
        n_positive = max(min_positive, int(round(max_vehicles * positive_ratio))) if counts.get(1, 0) else 0
        n_positive = min(n_positive, counts.get(1, 0), max(0, max_vehicles - 1))
        n_negative = min(max_vehicles - n_positive, counts.get(0, 0))

        positive_ids = (
            prepared.where(F.col("y_true") == 1)
            .select(self.vehicle_col)
            .orderBy(self.vehicle_col)
            .limit(n_positive)
        )
        negative_ids = (
            prepared.where(F.col("y_true") == 0)
            .select(self.vehicle_col)
            .orderBy(self.vehicle_col)
            .limit(n_negative)
        )
        return negative_ids.unionByName(positive_ids).distinct()

    def run(self) -> dict[str, Any]:
        self.log.info("Running preprocessing and optimized Spark-native windowing stage")
        if not self.config.get("execution", {}).get("development_only"):
            raise ValueError("Preparation is restricted to development data")
        if self.config.get("preprocessing", {}).get("winsorization", {}).get("enabled"):
            raise ValueError("Recorte no permitido")
        loader = self.loader()
        max_vehicles = self._max_vehicles()

        active_preparation_path(self.config).unlink(missing_ok=True)
        feature_folder = Path(self.config['paths'].get('feature_cache_dir',
                              str(self.ctx.paths.processed_dir / 'features')))
        pre_cfg = self.config.get('preprocessing', {})
        counter_cols = pre_cfg.get('approved_counter_columns', [])
        representation = pre_cfg.get('counter_representation', 'levels')
        histogram_groups = pre_cfg.get('approved_histogram_groups', {}) if pre_cfg.get('use_histogram_proportions', False) else {}
        marker = feature_folder / 'complete.json'
        metadata = None
        # Detailed final reports must be generated in their own run scope.
        detail = self.config.get('reporting', {}).get('preprocessing_detail', False)
        if self.config['paths'].get('feature_cache_dir') and not detail:
            try:
                if all(parquet_ready(feature_folder / split) for split in ('train', 'validation')):
                    metadata = PreprocessingMetadata(**read(marker))
                    if not metadata.selected_feature_cols:
                        metadata = None
            except (OSError, ValueError, TypeError, KeyError):
                metadata = None
        if metadata is None:
            marker.unlink(missing_ok=True)
            from scania_outliers.data.silver import development_readouts
            train_op = development_readouts(loader,self.config,"train")
            validation_op = development_readouts(loader,self.config,"validation")
            if train_op.select(self.vehicle_col).distinct().join(validation_op.select(self.vehicle_col).distinct(), self.vehicle_col, "inner").limit(1).count():
                raise ValueError("Train and validation share vehicle IDs")
            train_tte = loader.read_csv("train_tte")
            validation_labels = loader.read_csv("validation_labels")

            if max_vehicles is not None:
                if self.config['execution'].get('technical_eligible_only'):
                    size=int(self.config['windowing']['window_size'])
                    train_tte=train_tte.join(train_op.groupBy(self.vehicle_col).count().where(F.col('count')>=size).select(self.vehicle_col),self.vehicle_col,'inner')
                    validation_labels=validation_labels.join(validation_op.groupBy(self.vehicle_col).count().where(F.col('count')>=size).select(self.vehicle_col),self.vehicle_col,'inner')
                train_ids = self._debug_vehicle_ids(train_tte, max_vehicles, normal_only=True)
                val_ids = self._debug_vehicle_ids(validation_labels, max_vehicles)
                train_normal = train_op.join(train_ids, on=self.vehicle_col, how="inner")
                validation_labeled = attach_vehicle_labels(validation_op.join(val_ids, on=self.vehicle_col, how="inner"), validation_labels, vehicle_col=self.vehicle_col)
            else:
                train_normal = filter_normal_training_vehicles(train_op, train_tte, vehicle_col=self.vehicle_col)
                validation_labeled = attach_vehicle_labels(validation_op, validation_labels, vehicle_col=self.vehicle_col)



            pre_cfg = self.config.get("preprocessing", {})
            delta_feature_name = None
            if bool(pre_cfg.get("add_delta_time_feature", False)):
                delta_feature_name = str(pre_cfg.get("delta_time_feature_name", "delta_time_step"))
                train_normal = add_delta_time_feature(
                    train_normal,
                    vehicle_col=self.vehicle_col,
                    time_col=self.time_col,
                    output_col=delta_feature_name,
                )
                validation_labeled = add_delta_time_feature(
                    validation_labeled,
                    vehicle_col=self.vehicle_col,
                    time_col=self.time_col,
                    output_col=delta_feature_name,
                )

            counter_cols = pre_cfg.get('approved_counter_columns', [])
            representation = pre_cfg.get('counter_representation', 'levels')
            train_normal = add_counter_features(train_normal, self.vehicle_col, self.time_col, counter_cols, representation)
            validation_labeled = add_counter_features(validation_labeled, self.vehicle_col, self.time_col, counter_cols, representation)
            histogram_groups = pre_cfg.get('approved_histogram_groups', {}) if pre_cfg.get('use_histogram_proportions', False) else {}
            train_normal = add_histogram_proportions(train_normal, histogram_groups)
            validation_labeled = add_histogram_proportions(validation_labeled, histogram_groups)
            # Materialize engineered features once, not raw readouts with repeated
            # expensive lag/histogram expressions for every statistical action.
            train_normal = self._persist(train_normal, "train")
            validation_labeled = self._persist(validation_labeled, "validation")
            self.log.info("Fitting development-only preprocessing parameters")
            feature_cols = get_numeric_columns(train_normal, exclude=pre_cfg.get("exclude_columns", []))
            missing_report = DataQualityAnalyzer(train_normal).missing_report()
            constant_cols = constant_columns_fast(train_normal, feature_cols) if pre_cfg.get("drop_constant_columns", True) else []

            train_proc, val_proc, scaled_cols, metadata = apply_train_fitted_preprocessing(
                train_df=train_normal,
                validation_df=validation_labeled,
                feature_cols=feature_cols,
                missing_report=missing_report,
                constant_cols=constant_cols,
                max_missing_ratio=float(pre_cfg.get("max_missing_ratio", 0.8)),
                vehicle_col=self.vehicle_col,
                time_col=self.time_col,
                label_col=self.label_col,
                fill_strategy=str(pre_cfg.get("fill_strategy", "median")),
                approximate_quantile_relative_error=float(pre_cfg.get("approximate_quantile_relative_error", 0.05)),
                delta_time_feature=delta_feature_name,
                scaling_method=pre_cfg.get("scaling_method", "scalar_robust"),
            )

            if self.config.get("reporting", {}).get("preprocessing_detail", False):
                from scania_outliers.eda.report import preprocessing_report
                preprocessing_report(train_normal,train_proc,metadata.source_feature_cols,scaled_cols,self.vehicle_col,self.time_col,self.ctx.artifact_path("figures","preprocessing","before_after"))

            for name, frame in (("train", train_proc), ("validation", val_proc)):
                self.log.info("Materializing %s transformed features", name)
                write_parquet_bounded(frame, feature_folder / name, block_mb=32)
            dump(feature_folder / "complete.json", metadata.to_dict())
            train_normal.unpersist(blocking=True)
            validation_labeled.unpersist(blocking=True)
        else:
            self.log.info("[CACHED] Train-fitted features: %s", feature_folder)
        scaled_cols = metadata.selected_feature_cols
        spark = loader.spark
        train_proc = spark.read.parquet(str(feature_folder / 'train'))
        val_proc = spark.read.parquet(str(feature_folder / 'validation'))

        feature_rows = [
            {"source_feature": src, "scaled_feature": dst}
            for src, dst in zip(metadata.source_feature_cols, metadata.selected_feature_cols)
        ]
        save_rows_csv(feature_rows, self._run_table("preprocessing", "selected_features.csv"))
        dropped_rows = [{"feature": c, "reason": "missing_ratio"} for c in metadata.dropped_missing_cols]
        dropped_rows += [{"feature": c, "reason": "constant"} for c in metadata.dropped_constant_cols]
        save_rows_csv(dropped_rows, self._run_table("preprocessing", "dropped_features.csv"))
        save_rows_csv(
            [
                {
                    "feature": c,
                    "imputation_value": metadata.imputation_values.get(c) if metadata.imputation_values else None,
                    "center": metadata.scaling_values.get(c, {}).get("center") if metadata.scaling_values else None,
                    "scale": metadata.scaling_values.get(c, {}).get("scale") if metadata.scaling_values else None,
                }
                for c in metadata.source_feature_cols
            ],
            self._run_table("preprocessing", "train_fitted_parameters.csv"),
        )
        save_preprocessing_feature_summary(
            len(metadata.source_feature_cols),
            len(metadata.dropped_missing_cols),
            len(metadata.dropped_constant_cols),
            self._run_figure("preprocessing", "feature_selection_summary.png"),
        )

        w_cfg = self.config.get("windowing", {})
        builder = SparkWindowBuilder(
            vehicle_col=self.vehicle_col,
            time_col=self.time_col,
            window_size=int(w_cfg.get("window_size", 30)),
            stride=int(w_cfg.get("stride", 5)),
            label_policy=w_cfg.get("label_policy", "vehicle_label"),
        )
        partitions = int(w_cfg.get("parquet_partitions", self._partitions()))
        split_dfs = {"train": train_proc, "validation": val_proc}
        window_paths: dict[str, str] = {}
        split_metadata: dict[str, dict[str, Any]] = {}

        for split, df in split_dfs.items():
            self.log.info("Building %s windows with Spark", split)
            windows_df = builder.build(df, scaled_cols, max_vehicles=None, label_col=self.label_col, partitions=partitions)
            output_dir = self._windows_dir(split)
            meta = builder.write_parquet(windows_df, output_dir, partitions=partitions)
            self.log.info("%s windows: %s across %s vehicles", split, meta.n_windows, meta.n_vehicles)
            window_paths[f"{split}_windows"] = str(output_dir)
            split_metadata[split] = meta.to_dict()

        save_rows_csv(
            [{"split": split, **meta} for split, meta in split_metadata.items()],
            self._run_table("preprocessing", "window_summary_by_split.csv"),
        )
        save_windows_by_split_plot(split_metadata, self._run_figure("preprocessing", "windows_by_split.png"))

        metadata_payload = metadata.to_dict()
        metadata_payload.update(
            {
                "approved_counter_columns": counter_cols,
                "counter_representation": representation,
                "histogram_groups_used": histogram_groups,
                "window_format": "parquet",
                "use_pandas": False,
                "splits": split_metadata,
                "window_size": int(w_cfg.get("window_size", 30)),
                "stride": int(w_cfg.get("stride", 5)),
                "label_policy": w_cfg.get("label_policy", "vehicle_label"),
                "execution_mode": self.config.get("execution", {}).get("mode", "debug"),
                "max_vehicles": max_vehicles,
            }
        )

        # Shared working metadata plus run-scoped evidence.
        active_meta = self.ctx.paths.processed_dir / "metadata" / "preprocessing_metadata.json"
        save_json(metadata_payload, active_meta)
        run_meta = self.ctx.artifact_path("manifests", "preprocessing_metadata.json")
        save_json(metadata_payload, run_meta)
        active_prep = write_active_preparation(
            self.config,
            self.ctx.run_id,
            extra={"window_paths": window_paths, "preprocessing_metadata": str(active_meta)},
        )
        prep_payload = json.loads(active_prep.read_text(encoding="utf-8"))
        save_json(prep_payload, self.ctx.artifact_path("manifests", "preparation.json"))

        output = {"window_paths": window_paths, "metadata_path": str(run_meta), "active_preparation": str(active_prep), **metadata_payload}
        self.ctx.save_stage_manifest("preprocess", output)
        return output


