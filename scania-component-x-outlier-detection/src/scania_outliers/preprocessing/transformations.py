from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, List

try:
    from pyspark.sql import DataFrame, Window
    from pyspark.sql import functions as F
except Exception:  # pragma: no cover
    DataFrame = Any  # type: ignore
    F = None  # type: ignore
    Window = Any  # type: ignore


@dataclass
class PreprocessingMetadata:
    selected_feature_cols: list[str]
    source_feature_cols: list[str]
    dropped_missing_cols: list[str]
    dropped_constant_cols: list[str]
    max_missing_ratio: float
    fill_strategy: str
    scaler_fit_split: str = "train"
    scaling_method: str = "scalar_robust"
    imputation_values: dict[str, float] | None = None
    scaling_values: dict[str, dict[str, float]] | None = None
    delta_time_feature: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def get_numeric_columns(df: DataFrame, exclude: list[str] | None = None) -> List[str]:
    """Return numeric columns excluding identifiers and target-like fields."""
    exclude = set(exclude or [])
    numeric_types = {"int", "bigint", "double", "float", "long", "short", "decimal"}
    return [c for c, t in df.dtypes if any(t.startswith(nt) for nt in numeric_types) and c not in exclude]


def _safe_numeric(col_name: str, fill_value: float | None = None):
    """Numeric Spark expression that treats null and NaN as missing."""
    value = F.col(col_name).cast("double")
    if fill_value is None:
        return F.when(value.isNull() | (F.isnan(value) | (F.abs(value) == F.lit(float("inf")))), None).otherwise(value)
    return F.when(value.isNull() | (F.isnan(value) | (F.abs(value) == F.lit(float("inf")))), F.lit(float(fill_value))).otherwise(value)


def columns_above_missing_ratio(missing_report, max_missing_ratio: float = 0.8) -> list[str]:
    return [
        str(row["column"])
        for row in missing_report
        if float(row.get("missing_ratio", 0.0)) > max_missing_ratio
    ]


def drop_columns_by_missing_ratio(df: DataFrame, missing_report, max_missing_ratio: float = 0.8) -> tuple[DataFrame, list[str]]:
    cols_to_drop = columns_above_missing_ratio(missing_report, max_missing_ratio)
    return df.drop(*cols_to_drop), cols_to_drop


def constant_columns_fast(df: DataFrame, columns: list[str]) -> list[str]:
    """Detect constant columns in a single Spark aggregation.

    The previous implementation executed one distinct/count job per column. With 100+
    SCANIA variables this was slow in Colab. This version computes min/max for all
    candidate numeric columns in one pass and marks a column as constant when min=max.
    """
    if not columns:
        return []
    exprs = []
    for c in columns:
        v = _safe_numeric(c)
        exprs.append(F.min(v).alias(f"{c}__min"))
        exprs.append(F.max(v).alias(f"{c}__max"))
    row = df.select(*exprs).collect()[0].asDict()
    constant: list[str] = []
    for c in columns:
        mn = row.get(f"{c}__min")
        mx = row.get(f"{c}__max")
        if mn is None and mx is None:
            constant.append(c)
        elif mn == mx:
            constant.append(c)
    return constant


def bounded_approx_quantiles(df, columns, probabilities, relative_error, chunk_size=32):
    """Bound concurrent Spark quantile summaries for wide representations."""
    result = []
    for start in range(0, len(columns), chunk_size):
        group = columns[start:start + chunk_size]
        result.extend(df.select(*group).approxQuantile(group, probabilities, float(relative_error)))
    return result


def fit_imputation_values(df: DataFrame, input_cols: list[str], strategy: str = "median", relative_error: float = 0.05) -> dict[str, float]:
    """Fit imputation values on train only without Spark ML Imputer.

    `approxQuantile` accepts a list of columns and avoids creating a large ML vector.
    For Colab this is much lighter than fitting `Imputer` + `VectorAssembler` over
    the full wide dataframe.
    """
    if not input_cols:
        return {}
    strategy = strategy.lower()
    if strategy == "median":
        quantiles = bounded_approx_quantiles(df.select(*[_safe_numeric(c).alias(c) for c in input_cols]), input_cols, [0.5], relative_error)
        values = {}
        for c, qs in zip(input_cols, quantiles):
            values[c] = float(qs[0]) if qs else 0.0
        return values

    raise ValueError(f"Unsupported fill_strategy: {strategy}")


def fit_std_fallback(df, input_cols, fill_values):
    """Population standard deviations used only as a robust-scale fallback."""
    row = df.select(*[F.stddev_pop(_safe_numeric(c, fill_values[c])).alias(c) for c in input_cols]).first().asDict()
    return {c: float(row[c] or 0.0) for c in input_cols}


def robust_scale_parameters(quantiles, standard_scale, epsilon=1e-12):
    """Return median, positive scale and explicit fallback, without clipping observations."""
    import math
    q05, q25, median, q75, q95 = map(float, quantiles)
    iqr = q75 - q25
    # The relative floor detects numerical cancellation, not small valid units.
    floor = epsilon * max(abs(q25), abs(q75), 1e-30)
    if math.isfinite(iqr) and iqr > floor:
        return median, iqr, "iqr"
    wide = q95 - q05
    if math.isfinite(wide) and wide > floor:
        return median, wide, "p05_p95"
    if math.isfinite(standard_scale) and standard_scale > 0:
        return median, float(standard_scale), "std_fallback"
    return median, 1.0, "unit_fallback"


def fit_robust_scaling_values(df, input_cols, fill_values, relative_error=0.001):
    if not input_cols:
        return {}
    # Quantiles are estimated on the actual imputed training representation.
    filled = df.select(*[_safe_numeric(c, fill_values[c]).alias(c) for c in input_cols])
    qs = bounded_approx_quantiles(filled, input_cols, [.05, .25, .5, .75, .95], relative_error)
    standard = fit_std_fallback(df, input_cols, fill_values)
    out = {}
    for c, q in zip(input_cols, qs):
        if len(q) != 5:
            raise ValueError(f"Missing training quantiles for {c}")
        center, scale, method = robust_scale_parameters(q, standard[c])
        out[c] = {'center': center, 'scale': scale,
                  'scale_rule': method, 'quantiles': q, 'standard_deviation': standard[c]}
    return out


def add_counter_features(df, vehicle_col, time_col, columns=(), representation="levels"):
    """Explicitly approved cumulative channels only. No semantic inference from test.

    Preserve original levels in combined representations. Negative increments indicate
    a possible reset: mark it, leave the increment/rate missing for train-only imputation.
    The first reading has no predecessor. A non-positive gap cannot define a rate.
    """
    if representation not in ('levels', 'levels_increments', 'levels_rates'):
        raise ValueError('Unknown counter representation')
    if representation == 'levels':
        return df
    if not columns:
        raise ValueError('Counter representation requires explicitly approved columns')
    if set(columns) - set(df.columns) or {vehicle_col,time_col,'y_true','class_label','in_study_repair'} & set(columns):
        raise ValueError('Invalid cumulative channel list')
    w = Window.partitionBy(vehicle_col).orderBy(time_col)
    gap = F.col(time_col).cast('double') - F.lag(F.col(time_col).cast('double')).over(w)
    extra = []
    for c in columns:
        value = _safe_numeric(c)
        previous = F.lag(value).over(w)
        diff = value - previous
        valid = previous.isNotNull() & value.isNotNull() & (diff >= 0)
        extra.append(F.when(previous.isNull() | value.isNull(), None).otherwise((diff < 0).cast('double')).alias(c+'__reset'))
        if representation == 'levels_rates':
            extra.append(F.when(valid & (gap > 0), diff/gap).alias(c+'__rate'))
        else:
            extra.append(F.when(valid, diff).alias(c+'__increment'))
    if any(c in df.columns for c in [str(x) + suffix for x in columns for suffix in ('__reset','__rate','__increment')]):
        raise ValueError('Derived feature names collide with original columns')
    return df.select('*', *extra)


def add_delta_time_feature(
    df: DataFrame,
    vehicle_col: str = "vehicle_id",
    time_col: str = "time_step",
    output_col: str = "delta_time_step",
) -> DataFrame:
    """Add the gap from the previous readout within each vehicle.

    The first readout of each vehicle receives 0.0. This makes the irregular
    sampling interval explicit to the model instead of using `time_step` only as
    an ordering key.
    """
    w = Window.partitionBy(vehicle_col).orderBy(time_col)
    previous = F.lag(F.col(time_col).cast("double")).over(w)
    delta = F.col(time_col).cast("double") - previous
    return df.withColumn(output_col, F.coalesce(delta, F.lit(0.0)).cast("double"))


def apply_scalar_preprocessing(
    df: DataFrame,
    input_cols: list[str],
    fill_values: dict[str, float],
    scaling_values: dict[str, dict[str, float]],
    vehicle_col: str = "vehicle_id",
    time_col: str = "time_step",
    label_col: str = "y_true",
    output_prefix: str = "x",
) -> tuple[DataFrame, list[str]]:
    """Apply imputation and robust scaling using one Spark select.

    This avoids VectorAssembler, StandardScaler and vector_to_array, which created a
    very large Spark plan and caused the Java gateway to die in Colab.
    """
    missing = set(input_cols) - set(df.columns)
    if missing:
        raise ValueError(f"Missing frozen features: {sorted(missing)}")
    out_cols = [F.col(vehicle_col), F.col(time_col)]
    if label_col in df.columns:
        out_cols.append(F.col(label_col).cast("int").alias(label_col))

    scaled_cols: list[str] = []
    for i, c in enumerate(input_cols):
        out_name = f"{output_prefix}_{i}"
        center = float(scaling_values[c]["center"])
        scale = float(scaling_values[c]["scale"])
        fill = float(fill_values[c])
        if not all(map(math.isfinite, (center, scale, fill))) or scale <= 0:
            raise ValueError(f"Invalid frozen preprocessing parameters for {c}")
        filled = _safe_numeric(c, fill)
        scaled = ((filled - F.lit(center)) / F.lit(scale)).cast("float").alias(out_name)
        out_cols.append(scaled)
        scaled_cols.append(out_name)

    return df.select(*out_cols), scaled_cols


def apply_train_fitted_preprocessing(
    train_df: DataFrame,
    validation_df: DataFrame,
    feature_cols: list[str],
    missing_report,
    constant_cols: list[str] | None = None,
    max_missing_ratio: float = 0.8,
    vehicle_col: str = "vehicle_id",
    time_col: str = "time_step",
    label_col: str = "y_true",
    fill_strategy: str = "median",
    approximate_quantile_relative_error: float = 0.05,
    delta_time_feature: str | None = None,
    scaling_method: str = "scalar_robust",
) -> tuple[DataFrame, DataFrame, list[str], PreprocessingMetadata]:
    """Leakage-safe scalar preprocessing fitted only on train.

    Optimized for Google Colab:
    - no Pandas/toPandas;
    - no Spark ML StandardScaler/VectorAssembler;
    - no iterative withColumn over 100+ features;
    - all imputation/scaling parameters are fitted only on train.
    """
    constant_cols = constant_cols or []
    missing_cols = [c for c in columns_above_missing_ratio(missing_report, max_missing_ratio) if c in feature_cols]
    drop_cols = sorted(set(missing_cols + [c for c in constant_cols if c in feature_cols]))
    selected = [c for c in feature_cols if c not in drop_cols]

    train_base = train_df.drop(*drop_cols) if drop_cols else train_df
    val_base = validation_df.drop(*drop_cols) if drop_cols else validation_df

    fill_values = fit_imputation_values(
        train_base,
        selected,
        strategy=fill_strategy,
        relative_error=approximate_quantile_relative_error,
    )
    if not selected:
        raise ValueError('No usable operational features')
    if scaling_method != 'scalar_robust':
        raise ValueError('Only robust scaling is supported')
    scaling_values = fit_robust_scaling_values(train_base, selected, fill_values, approximate_quantile_relative_error)

    train_out, scaled_cols = apply_scalar_preprocessing(
        train_base, selected, fill_values, scaling_values, vehicle_col=vehicle_col, time_col=time_col, label_col=label_col,
    )
    val_out, _ = apply_scalar_preprocessing(
        val_base, selected, fill_values, scaling_values, vehicle_col=vehicle_col, time_col=time_col, label_col=label_col,
    )
    metadata = PreprocessingMetadata(
        selected_feature_cols=scaled_cols,
        source_feature_cols=selected,
        dropped_missing_cols=missing_cols,
        dropped_constant_cols=[c for c in constant_cols if c in feature_cols],
        max_missing_ratio=max_missing_ratio,
        fill_strategy=fill_strategy,
        scaling_method=scaling_method,
        imputation_values=fill_values,
        scaling_values=scaling_values,
        delta_time_feature=delta_time_feature,
    )
    return train_out, val_out, scaled_cols, metadata


def clean_trajectory_keys(df, vehicle_col="vehicle_id", time_col="time_step"):
    """Reject invalid identifiers/times and ambiguous duplicate observations; drop exact duplicates."""
    time_value = F.col(time_col).cast("double")
    if df.where(F.col(vehicle_col).isNull() | time_value.isNull() | F.isnan(time_value) | (F.abs(time_value) == float("inf"))).limit(1).count():
        raise ValueError("Missing or nonfinite trajectory key")
    clean = df.withColumn(time_col,time_value).dropDuplicates()
    if clean.groupBy(vehicle_col, time_col).count().where(F.col("count") > 1).limit(1).count():
        raise ValueError("Conflicting readouts for the same vehicle/time_step; resolve before modeling")
    return clean
