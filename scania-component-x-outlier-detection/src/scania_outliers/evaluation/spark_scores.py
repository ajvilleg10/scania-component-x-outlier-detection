"""Exact vehicle aggregation of scalar scores with Spark SQL; no model UDFs.

The GPU process writes bounded Arrow batches to local Parquet. This module runs
in a separate CPU process and returns only the aggregated vehicle records.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def aggregate_scores_spark(frame):
    from pyspark.sql import Window, functions as F

    order = Window.partitionBy('vehicle_id').orderBy('start_idx')
    group = Window.partitionBy('vehicle_id')
    ranked = (frame.select('vehicle_id', 'start_idx', 'y_true', 'outlier_score')
              .withColumn('_rank', F.row_number().over(order))
              .withColumn('_n', F.count('*').over(group)))
    # Same normalized window-index recency as the NumPy reference. For a
    # singleton, np.linspace(-3, 0, 1) is -3; the normalized mean is unchanged.
    ranked = ranked.withColumn('_x', F.when(F.col('_n') > 1,
                    (F.col('_rank') - 1) / (F.col('_n') - 1)).otherwise(F.lit(0.0)))
    ranked = ranked.withColumn('_w', F.exp(3.0 * F.col('_x') - 3.0))
    s = F.col('outlier_score')
    out = ranked.groupBy('vehicle_id').agg(
        F.max(s).alias('max_score'), F.avg(s).alias('mean_score'),
        # Exact linear interpolation, matching numpy.percentile; no sketch.
        F.expr('percentile(outlier_score, array(0.5D, 0.9D, 0.95D, 0.99D))').alias('_q'),
        F.max(F.when(F.col('_rank') == F.col('_n'), s)).alias('last_window_score'),
        F.avg(F.when(F.col('_rank') > F.col('_n') - 3, s)).alias('last_k_mean_score'),
        (F.sum(s * F.col('_w')) / F.sum('_w')).alias('recent_weighted_score'),
        F.when(F.count('*') > 1, F.covar_pop(s, F.col('_x')) / F.var_pop('_x')).otherwise(F.lit(0.0)).alias('score_trend'),
        F.count('*').alias('n_windows'),
        F.coalesce(F.max(F.when(F.col('y_true') >= 0, F.col('y_true'))), F.lit(-1)).alias('y_true'),
    )
    for i, name in enumerate(('median_score', 'p90_score', 'p95_score', 'p99_score')):
        out = out.withColumn(name, F.col('_q')[i])
    return (out.drop('_q')
            .withColumn('any_outlier', F.lit(0))
            .withColumn('outlier_window_ratio', F.lit(0.0)))


def main():
    from scania_outliers.infrastructure.spark_session import create_spark_session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scores', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    spark = create_spark_session(cfg)
    try:
        frame = spark.read.parquet(args.scores)
        out = aggregate_scores_spark(frame)
        # Only one row per vehicle crosses the JVM/Python boundary; write
        # incrementally rather than collecting the full window-level table.
        with Path(args.output).open('w', encoding='utf-8') as f:
            for row in out.toLocalIterator():
                f.write(json.dumps(row.asDict(), allow_nan=False) + '\n')
    finally:
        spark.stop()


if __name__ == '__main__':
    main()
