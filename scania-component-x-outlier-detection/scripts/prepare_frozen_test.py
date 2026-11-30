"""Transform test with already fitted TRAIN metadata, never refit preprocessing."""
from pathlib import Path
import argparse, json, sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scania_outliers.config import load_config
from scania_outliers.data.ingestion import ScaniaDataLoader
from scania_outliers.infrastructure.spark_session import create_spark_session
from scania_outliers.data.labels import attach_vehicle_labels
from scania_outliers.preprocessing.transformations import add_delta_time_feature, add_counter_features, apply_scalar_preprocessing, clean_trajectory_keys
from scania_outliers.features.semantics import add_histogram_proportions
from scania_outliers.features.windowing import SparkWindowBuilder
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.eda.temporal_analysis import time_step_gap_report, trajectory_length_report

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--metadata',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    cfg=load_config(a.config);meta=json.loads(Path(a.metadata).read_text());out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if cfg['execution'].get('development_only'): raise RuntimeError('Test is forbidden in development')
    spark=create_spark_session(cfg)
    try:
        loader=ScaniaDataLoader.from_config(spark,cfg); v=cfg['dataset']['vehicle_col']; t=cfg['dataset']['time_col']
        raw=loader.read_csv('test_operational'); op=clean_trajectory_keys(raw,v,t)
        # The public study CLI reaches this script only after all frozen fits exist.
        report_root=out.parent.parent/'02_eda'/'test'
        if not (report_root/'summary.json').exists() and out.parent.name=='test_cache':
            from scania_outliers.eda.report import explore
            summary=explore(raw,loader.read_csv('test_labels'),report_root,v,t,'class_label')
            (report_root/'summary.json').write_text(json.dumps(summary,indent=2))
        train_ids=loader.read_csv('train_tte').select(v).distinct(); val_ids=loader.read_csv('validation_labels').select(v).distinct(); test_ids=op.select(v).distinct()
        if test_ids.join(train_ids,v,'inner').limit(1).count() or test_ids.join(val_ids,v,'inner').limit(1).count(): raise ValueError('Official test vehicles overlap development')
        df=attach_vehicle_labels(op,loader.read_csv('test_labels'),vehicle_col=v)
        delta=meta.get('delta_time_feature')
        if delta: df=add_delta_time_feature(df,v,t,delta)
        df=add_counter_features(df,v,t,meta.get("approved_counter_columns",[]),meta.get("counter_representation","levels"))
        df=add_histogram_proportions(df,meta.get("histogram_groups_used",{}))
        transformed,cols=apply_scalar_preprocessing(df,meta['source_feature_cols'],meta['imputation_values'],meta['scaling_values'],vehicle_col=v,time_col=t)
        if cols!=meta['selected_feature_cols']: raise ValueError('Frozen feature order mismatch')
        builder=SparkWindowBuilder(v,t,meta['window_size'],meta['stride']); report=builder.write_parquet(builder.build(transformed,cols,label_col='y_true',partitions=cfg['windowing'].get('parquet_partitions',64)),out/'test',cfg['windowing'].get('parquet_partitions',64))
        (out/'test_manifest.json').write_text(json.dumps({'windowing':report.to_dict(),'source_identity':raw_source_identity(cfg),'temporal_gaps':time_step_gap_report(op,v,t),'trajectory_lengths':trajectory_length_report(op,v)},indent=2,default=str))
    finally:
        try: spark.stop()
        except Exception: pass  # Preserve original failure if JVM terminated.
if __name__=='__main__': main()
