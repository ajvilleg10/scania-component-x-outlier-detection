"""Synthetic CSV -> Spark -> Parquet -> detector -> frozen test integration.

No official SCANIA files are used. Run in Colab after installing dependencies.
"""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def write_csv(path, header, rows):
    with path.open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def test_csv_parquet_detectors_and_frozen_test(tmp_path):
    pytest.importorskip('pyspark')
    pytest.importorskip('pyarrow')
    from scania_outliers.modeling.optimization import protocol as p
    from scania_outliers.modeling.datasets import inspect_parquet_windows
    import pyarrow.dataset as ds
    cfg = yaml.safe_load((ROOT / 'config/config.smoke.yaml').read_text())
    raw = tmp_path / 'raw'; raw.mkdir()
    cfg['paths'].update(drive_root=str(tmp_path), raw_dir=str(raw), raw_dir_alternative=str(raw), processed_dir=str(tmp_path/'processed'), experiments_dir=str(tmp_path/'experiments'))
    cfg['paths']['silver_dir']=str(tmp_path/'silver')
    cfg['spark'].update(master='local[2]', driver_memory='1g', shuffle_partitions=2)
    cfg['windowing']['parquet_partitions'] = 2
    cfg['modeling']['device'] = 'cpu'
    cfg['execution']['technical_eligible_only'] = True
    def save_operational(split, ids, offset=0):
        write_csv(raw / cfg['dataset']['files'][split+'_operational'], ['vehicle_id','time_step','sensor_a','sensor_b'], [(v,t,offset+v%7+t*.3,offset+np.sin(t+v)) for v in ids for t in range(13)])
    train = list(range(1,9)); val = list(range(101,121)); test = list(range(201,205))
    save_operational('train',train);save_operational('validation',val)
    write_csv(raw/cfg['dataset']['files']['train_tte'],['vehicle_id','in_study_repair'],[(v,0) for v in train])
    write_csv(raw/cfg['dataset']['files']['validation_labels'],['vehicle_id','class_label'],[(v,int(v%5==0)) for v in val])
    # The development EDA must run without official test data.
    from scania_outliers.eda.report import explore
    from scania_outliers.infrastructure.spark_session import create_spark_session
    from scania_outliers.data.ingestion import ScaniaDataLoader
    spark=create_spark_session(cfg)
    try:
        loader=ScaniaDataLoader.from_config(spark,cfg)
        from scania_outliers.data.validation import validate_development
        _,validation=validate_development(loader,cfg)
        assert validation['test_inspected'] is False and validation['splits']['train']['vehicles']==8
        summary=explore(loader.read_csv('train_operational'),loader.read_csv('train_tte'),tmp_path/'eda',label='in_study_repair',sample_limit=100)
        assert summary['rows']==8*13 and summary['vehicles']==8
        assert (tmp_path/'eda/tables/descriptive_statistics.csv').exists()
        assert (tmp_path/'eda/figures/boxplots_00.png').exists()
    finally:spark.stop()
    params=p.technical_parameters(cfg)
    # No test files exist during preparation; test access would fail.
    _,windows,meta_path=p.prepare(cfg,params,tmp_path/'study')
    assert not (windows/'test').exists()
    info=inspect_parquet_windows(windows/'train')
    assert info['window_size']==10 and info['n_features']>=2
    meta=p.read(meta_path)
    assert meta['scaler_fit_split']=='train' and 'winsor_bounds' not in meta
    rows=ds.dataset(str(windows/'validation'),format='parquet').to_table(columns=['start_idx','vehicle_id']).to_pylist()
    assert set(r['start_idx'] for r in rows)=={0,3}
    refs=p.labels(cfg,'validation'); neg=sorted(v for v in p.eligible_ids(windows/'validation') if refs[v]==0)
    parts={'early':neg[:len(neg)//2]}
    X,_=p.last_windows(windows/'validation',neg[len(neg)//2:])
    for model in p.MODELS:
        obj,hist=p.fit_detector(model,params,cfg,windows,parts,42,1)
        result=p.scorer(model,obj,'cpu')(X)
        assert result.shape==(len(X),) and np.isfinite(result).all()
    # Now create independent test and reuse the saved training metadata.
    save_operational('test',test,offset=1000)
    write_csv(raw/cfg['dataset']['files']['test_labels'],['vehicle_id','class_label'],[(v,i) for i,v in enumerate(test)])
    frozen=p.config_for(cfg,params,False)
    config_path=tmp_path/'frozen.yaml';config_path.write_text(yaml.safe_dump(frozen))
    out=tmp_path/'frozen_test'
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_frozen_test.py'),'--config',str(config_path),'--metadata',str(meta_path),'--output',str(out)],cwd=ROOT,check=True)
    test_rows=ds.dataset(str(out/'test'),format='parquet').to_table(columns=['vehicle_id','X','start_idx']).to_pylist()
    assert len(test_rows)==8 and {r['start_idx'] for r in test_rows}=={0,3}
    assert {str(r['vehicle_id']) for r in test_rows}==set(map(str,test))
    assert max(np.asarray([r['X'] for r in test_rows])[:,:,0].ravel()) > 10
    assert p.read(meta_path)==meta
