import copy
from pathlib import Path
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader
from scania_outliers.modeling.optimization import protocol as p
from scania_outliers.preprocessing.transformations import robust_scale_parameters
from scania_outliers.features.semantics import counter_admissible, COUNTERS, HISTOGRAMS
from scania_outliers.evaluation.positive_control import inject_drift,inject_correlation_break
from scania_outliers.evaluation.vehicle_level import aggregate_vehicle_scores
from scania_outliers.modeling.training.trainer import TrainingConfig
from scania_outliers.modeling.training.detector_trainers import build_trainer
from scania_outliers.modeling.datasets import WindowDataset
from scania_outliers.modeling.model_factory import ModelFactory
from scania_outliers.utils.reproducibility import set_global_seed


def test_robust_scaler_preserves_extreme_magnitude_and_fallbacks():
    center,scale,rule=robust_scale_parameters([0,1,2,3,6],10)
    assert (center,scale,rule)==(2,2,'iqr')
    assert (1000-center)/scale>(100-center)/scale>0
    assert robust_scale_parameters([0,0,0,0,4],9)==(0,4,'p05_p95')
    assert robust_scale_parameters([0]*5,3)==(0,3,'std_fallback')
    assert robust_scale_parameters([0]*5,0)==(0,1,'unit_fallback')


def test_primary_no_clip_and_semantic_search():
    import optuna
    base={'preprocessing':{'approved_counter_columns':['171_0'],'approved_histogram_groups':{'167':HISTOGRAMS['167']}}}
    for m in p.MODELS:
        t=optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=1)).ask()
        q=p.suggest(t,m,base)
        assert q['clip']=='none' and q['scaler']=='scalar_robust'
        assert q['window_size'] in p.WINDOWS and q['representation'] in ('levels','levels_increments','levels_rates')
    assert len(COUNTERS)==8 and sum(map(len,HISTOGRAMS.values()))==97
    assert counter_admissible(100,5) and not counter_admissible(100,6) and not counter_admissible(99,0)


def test_chronological_scores_unsorted():
    rows=[{'vehicle_id':'v','start_idx':idx,'outlier_score':score,'y_true':0} for idx,score in [(8,9),(0,1),(4,2),(6,3)]]
    a=aggregate_vehicle_scores(rows)[0]
    assert a['last_window_score']==9 and a['last_k_mean_score']==pytest.approx(14/3)
    assert a['recent_weighted_score']>a['mean_score'] and a['score_trend']>0


def test_positive_controls_reproducible_and_preserve_marginals():
    x=np.arange(2*8*4,dtype='float32').reshape(2,8,4)
    d=inject_drift(x,seed=123); assert np.array_equal(d,inject_drift(x,seed=123)) and np.array_equal(d[:,0],x[:,0]) and np.any(d!=x)
    c=inject_correlation_break(x,seed=123);assert np.any(c!=x) and np.array_equal(np.sort(x,axis=1),np.sort(c,axis=1))


@pytest.mark.parametrize('model',p.MODELS[:3])
def test_epoch_resume_restores_full_training(model,tmp_path):
    X=np.random.default_rng(1).normal(size=(8,5,3)).astype('float32')
    cfg={'modeling':{model:{'hidden_dim':8,'latent_dim':4,'d_model':8,'n_heads':2,'num_layers':1,'dim_feedforward':8,'dropout':.1}}}
    def run(path=None,callback=None):
        set_global_seed(123);obj=ModelFactory.create(model,3,5,cfg)
        tc=TrainingConfig(epochs=3,patience=5,device='cpu',checkpoint_path=str(path) if path else None,checkpoint_identity='test',epoch_callback=callback)
        loader=DataLoader(WindowDataset(X),batch_size=4)
        h=build_trainer(model,obj,tc).fit(loader,loader)
        return h,{k:v.clone() for k,v in obj.state_dict().items()}
    normal,weights=run(); checkpoint=tmp_path/'resume.pt'
    def stop(epoch,loss):
        if epoch==2: raise RuntimeError('interrupt')
    with pytest.raises(RuntimeError,match='interrupt'): run(checkpoint,stop)
    assert checkpoint.exists()
    resumed,new=run(checkpoint)
    assert resumed['optimizer_steps']==normal['optimizer_steps'] and resumed['val_loss']==pytest.approx(normal['val_loss'])
    for k in weights: assert torch.allclose(weights[k],new[k],rtol=1e-5,atol=1e-6),k


def test_config_inventory():
    assert p.PRIMARY=='last_window_score'
    assert {x.name for x in (Path(__file__).resolve().parents[1]/'config').iterdir()}=={'config.study.yaml','config.smoke.yaml'}


def test_spark_train_only_scaling_and_engineering():
    pytest.importorskip('pyspark')
    from pyspark.sql import SparkSession
    from scania_outliers.preprocessing.transformations import add_counter_features,fit_robust_scaling_values,apply_scalar_preprocessing
    spark=SparkSession.builder.master('local[1]').appName('v42-test').config('spark.ui.enabled','false').getOrCreate()
    try:
        train=spark.createDataFrame([(1,0.,0.),(1,2.,4.),(1,4.,2.),(1,6.,6.),(1,8.,8.)],['vehicle_id','time_step','171_0'])
        rows=add_counter_features(train,'vehicle_id','time_step',['171_0'],'levels_rates').orderBy('time_step').collect()
        assert rows[1]['171_0__rate']==2 and rows[2]['171_0__reset']==1 and rows[2]['171_0__rate'] is None
        stats=fit_robust_scaling_values(train,['171_0'],{'171_0':4.})
        val=spark.createDataFrame([(2,0.,1000.),(2,2.,2000.)],['vehicle_id','time_step','171_0'])
        out,_=apply_scalar_preprocessing(val,['171_0'],{'171_0':4.},stats)
        a,b=[r['x_0'] for r in out.orderBy('time_step').collect()];assert b>a>0
    finally: spark.stop()
