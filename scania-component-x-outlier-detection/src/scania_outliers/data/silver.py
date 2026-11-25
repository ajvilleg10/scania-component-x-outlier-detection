"""Reusable validated operational readouts; no train-fitted transformations."""
from pathlib import Path
import hashlib,json
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.preprocessing.transformations import clean_trajectory_keys


def development_readouts(loader,cfg,split):
    if split not in ('train','validation') or not cfg['execution'].get('development_only'):raise ValueError('Silver is development-only')
    v=cfg['dataset']['vehicle_col'];t=cfg['dataset']['time_col']
    if not cfg.get('paths',{}).get('silver_dir'):return clean_trajectory_keys(loader.read_csv(split+'_operational'),v,t)
    identity=raw_source_identity(cfg)[split+'_operational'];key=hashlib.sha256(json.dumps([identity,v,t,'clean_keys_v1'],sort_keys=True).encode()).hexdigest()[:20]
    folder=Path(cfg['paths']['silver_dir'])/split/key; data=folder/'readouts'; marker=folder/'complete.json'
    if not marker.exists() or not (data/'_SUCCESS').exists():
        marker.unlink(missing_ok=True);frame=clean_trajectory_keys(loader.read_csv(split+'_operational'),v,t);frame.write.mode('overwrite').parquet(str(data));marker.write_text(json.dumps({'raw_identity':identity,'keys':[v,t]}))
    return loader.spark.read.parquet(str(data))
