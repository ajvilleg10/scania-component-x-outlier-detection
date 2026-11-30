from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

try:
    from pyspark.sql import DataFrame
    from pyspark.sql import functions as F
except Exception:  # pragma: no cover
    DataFrame = object  # type: ignore

LabelPolicy = Literal["vehicle_label", "max_label_in_window", "unlabeled"]


@dataclass(frozen=True)
class SparkWindowMetadata:
    n_windows: int
    n_vehicles: int
    window_size: int
    stride: int
    n_features: int
    output_path: str

    def to_dict(self) -> dict:
        return {
            "n_windows": int(self.n_windows),
            "n_vehicles": int(self.n_vehicles),
            "window_size": int(self.window_size),
            "stride": int(self.stride),
            "n_features": int(self.n_features),
            "output_path": self.output_path,
        }


class SparkWindowBuilder:
    """Build fixed-length multivariate windows directly with Spark.

    This builder avoids DataFrame.toPandas(). Windows are persisted as Parquet,
    which is safer for Colab and scalable enough for the SCANIA Component X files.
    """

    def __init__(
        self,
        vehicle_col: str = "vehicle_id",
        time_col: str = "time_step",
        window_size: int = 30,
        stride: int = 5,
        label_policy: LabelPolicy = "vehicle_label",
    ):
        self.vehicle_col = vehicle_col
        self.time_col = time_col
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.label_policy = label_policy
        if self.window_size < 1 or self.stride < 1 or self.stride > self.window_size:
            raise ValueError("Require 1 <= stride <= window_size")

    def _filter_debug_vehicles(self, df: DataFrame, max_vehicles: int | None) -> DataFrame:
        if max_vehicles is None:
            return df
        vehicles = df.select(self.vehicle_col).distinct().limit(int(max_vehicles))
        return df.join(vehicles, on=self.vehicle_col, how="inner")

    def build(self, df: DataFrame, feature_cols: list[str], max_vehicles: int | None = None, label_col: str | None = None, partitions: int | None = None) -> DataFrame:
        if not feature_cols:
            raise ValueError("feature_cols cannot be empty when building Spark windows")

        work = self._filter_debug_vehicles(df, max_vehicles)
        feature_array = F.array(*[F.col(c).cast("float") for c in feature_cols])

        selected = [
            F.col(self.vehicle_col),
            F.col(self.time_col),
            feature_array.alias("features"),
        ]
        use_label = bool(label_col and label_col in work.columns and self.label_policy != "unlabeled")
        if use_label:
            selected.append(F.col(label_col).cast("int").alias("row_label"))

        work = work.select(*selected)
        if partitions is not None:
            work = work.repartition(int(partitions), self.vehicle_col)

        if use_label:
            seq_item = F.struct(
                F.col(self.time_col).alias("time_step"),
                F.col("features").alias("features"),
                F.col("row_label").alias("label"),
            )
        else:
            seq_item = F.struct(
                F.col(self.time_col).alias("time_step"),
                F.col("features").alias("features"),
            )

        grouped = (
            work
            .groupBy(self.vehicle_col)
            .agg(F.sort_array(F.collect_list(seq_item)).alias("sequence"))
            .withColumn("sequence_length", F.size("sequence"))
            .where(F.col("sequence_length") >= F.lit(self.window_size))
        )

        starts = grouped.withColumn(
            "start_idx",
            F.explode(F.array_union(F.sequence(F.lit(0), F.col("sequence_length") - F.lit(self.window_size), F.lit(self.stride)), F.array(F.col("sequence_length") - F.lit(self.window_size)))),
        )

        windows = (
            starts
            .withColumn("window", F.slice(F.col("sequence"), F.col("start_idx") + F.lit(1), self.window_size))
            .withColumn("X", F.expr("transform(window, x -> x.features)"))
            .withColumn("start_time_step", F.expr("element_at(window, 1).time_step"))
            .withColumn("end_time_step", F.expr(f"element_at(window, {self.window_size}).time_step"))
            .withColumn("window_id", F.concat_ws("_", F.col(self.vehicle_col).cast("string"), F.col("start_idx").cast("string")))
        )

        if use_label:
            if self.label_policy == "vehicle_label":
                # Vehicle-level labels are repeated across rows after joining; max keeps a single vehicle reference.
                label_expr = "aggregate(transform(window, x -> coalesce(x.label, -1)), -1, (acc, x) -> greatest(acc, x))"
            elif self.label_policy == "max_label_in_window":
                label_expr = "aggregate(transform(window, x -> coalesce(x.label, -1)), -1, (acc, x) -> greatest(acc, x))"
            else:
                label_expr = "-1"
            windows = windows.withColumn("y_true", F.expr(label_expr).cast("int"))
        else:
            windows = windows.withColumn("y_true", F.lit(-1).cast("int"))

        return windows.select(
            "window_id",
            F.col(self.vehicle_col).alias("vehicle_id"),
            "start_idx",
            "start_time_step",
            "end_time_step",
            "X",
            "y_true",
        )

    def write_parquet(self, windows_df: DataFrame, output_path: str | Path, partitions: int = 64) -> SparkWindowMetadata:
        """Stream window output once; never cache or shuffle expanded tensors."""
        from scania_outliers.infrastructure.parquet_io import write_parquet_bounded
        output_path = Path(output_path)
        spark = windows_df.sparkSession
        # The upstream groupBy already partitions by vehicle. Disable AQE
        # coalescing here: small inputs can expand into very large windows.
        # Do not repartition X after explode (that shuffles overlapping tensors).
        coalesce_key = "spark.sql.adaptive.coalescePartitions.enabled"
        previous = spark.conf.get(coalesce_key)
        try:
            spark.conf.set(coalesce_key, "false")
            write_parquet_bounded(windows_df, output_path, block_mb=16)
        finally:
            try:
                spark.conf.set(coalesce_key, previous)
            except Exception:
                # Preserve the original exception if the JVM has terminated.
                pass
        written = spark.read.parquet(str(output_path))
        counts = written.agg(F.count("*").alias("n_windows"),
                             F.countDistinct("vehicle_id").alias("n_vehicles")).first()
        first = written.select(F.size(F.element_at("X", 1)).alias("n_features")).head()
        return SparkWindowMetadata(
            n_windows=int(counts["n_windows"]), n_vehicles=int(counts["n_vehicles"]),
            window_size=self.window_size, stride=self.stride,
            n_features=int(first["n_features"]) if first is not None else 0,
            output_path=str(output_path),
        )
