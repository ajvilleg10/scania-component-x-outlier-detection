import copy
from pathlib import Path
import numpy as np
import pytest
from sklearn.metrics import f1_score
from scania_outliers.modeling.optimization import protocol as p
from scania_outliers.evaluation.threshold import best_f1_threshold
from scania_outliers.infrastructure.run_state import preparation_fingerprint


def test_stratified_partitions_disjoint_reproducible():
    ref={str(i):int(i%5==0) for i in range(200)}
    a=p.partition(ref); b=p.partition(ref)
    assert a==b
    groups=[set(a[k]) for k in ('early_all','selection_all','calibration')]
    assert [len(g) for g in groups]==[80,60,60]
    assert sum(map(len,groups))==len(set.union(*groups))==len(ref)
    assert all(ref[i]==0 for i in a['early']+a['selection'])
    assert {ref[i] for i in a['calibration']}=={0,1}


def test_exact_f1_threshold_handles_ties_and_all_positive_prediction():
    scores=np.array([0.,0.,0.,0.0000001,99999.]); y=np.array([1,1,0,1,0])
    t=best_f1_threshold(y,scores)
    possible=[np.nextafter(scores.min(),-np.inf),*np.unique(scores)]
    assert f1_score(y,scores>t)==max(f1_score(y,scores>x,zero_division=0) for x in possible)


def test_preprocessing_fingerprint_tracks_settings():
    base={'preprocessing':{'add_delta_time_feature':True,'counter_representation':'levels'},'dataset':{},'windowing':{},'execution':{}}
    a=preparation_fingerprint(base,'r')
    for key in ('delta','clip'):
        c=copy.deepcopy(base)
        if key=='delta': c['preprocessing']['add_delta_time_feature']=False
        else: c['preprocessing']['counter_representation']='levels_rates'
        assert preparation_fingerprint(c,'r')!=a


def test_synthetic_objective_preserves_extremes():
    X=np.zeros((12,10,3),dtype=np.float32)
    score=lambda x:(x*x).mean((1,2))
    a,d=p.synthetic_objective(score,X)
    assert a==1 and len(d)==10
    meta={'source_feature_cols':['a','b','c']}
    b,_=p.synthetic_objective(score,X,metadata=meta)
    assert b==1


def test_no_clipping():
    import yaml
    cfg=yaml.safe_load((Path(__file__).resolve().parents[1]/'config/config.study.yaml').read_text())
    with pytest.raises(ValueError): p.config_for(cfg,{'window_size':30,'stride':5,'delta':True,'clip':'p1'})


def test_bootstrap_common_paired_differences():
    rows={}
    for m in p.MODELS:
        for seed in p.SEEDS:
            rows[m,seed]=[{'vehicle_id':str(i),'y_true':i%2,'last_window_score':float((i%2) if m!='lstm_autoencoder' else 1-i%2)} for i in range(12)]
    result=p.paired_differences(rows,p.SEEDS,set(str(i) for i in range(12)),20)
    assert result['usad']['roc_auc']['difference_vs_lstm']==1
    assert result['usad']['roc_auc']['ci95']==[1,1]
    result=p.evaluate_rows(rows['usad',42],.5,bootstrap=10)
    assert result['average_precision']==1 and result['ci95_stratified_vehicle_bootstrap']['f1_score']==[1,1]


def test_optuna_search_space_and_native_training(monkeypatch):
    import optuna
    import torch
    from torch.utils.data import DataLoader
    from scania_outliers.modeling.datasets import WindowDataset
    rng=np.random.default_rng(12); X=rng.normal(0,.2,(16,10,3)).astype('float32')
    from scania_outliers.modeling import strategies as strategy_module
    monkeypatch.setattr(strategy_module,'inspect_parquet_windows',lambda _: {'window_size':10,'n_features':3})
    monkeypatch.setattr(strategy_module,'loader',lambda *args,**kw:DataLoader(WindowDataset(X),batch_size=8))
    c={'modeling':{m:{} for m in p.MODELS},'project':{}}; c['modeling']['device']='cpu'
    for model in p.MODELS:
        st=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42))
        def objective(trial):
            params=p.suggest(trial,model); params['window_size']=10
            obj,hist=p.fit_detector(model,params,c,Path('synthetic'),{'early':['v']},42,1)
            val,_=p.synthetic_objective(p.scorer(model,obj,'cpu'),X[:4]); assert np.isfinite(val)
            if model!='isolation_forest': assert hist['optimizer_steps']>0
            return val
        st.optimize(objective,n_trials=1)
        assert 0<=st.best_value<=1


def test_development_fingerprint_ignores_test_file(tmp_path):
    (tmp_path/'train.csv').write_text('train');(tmp_path/'test.csv').write_text('test')
    c={'paths':{'raw_dir':str(tmp_path)},'dataset':{'files':{'train_operational':'train.csv','test_operational':'test.csv'}},'execution':{'development_only':True}}
    before=p.raw_source_identity(c);(tmp_path/'test.csv').write_text('test changed')
    assert p.raw_source_identity(c)==before and 'test_operational' not in before
