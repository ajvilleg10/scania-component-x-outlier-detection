import math
import numpy as np
import pytest
import torch
import optuna
import yaml
from scania_outliers.infrastructure import migration
from scania_outliers.infrastructure.identity import dump,read,digest
from scania_outliers.modeling.training.numerics import safe_clip_gradients,NumericalTrialError
from scania_outliers.modeling.optimization.selection import optimize_remaining
from scania_outliers.modeling.optimization import frozen_plan as fp
from scania_outliers.modeling.optimization.settings import MODELS, SEEDS


def test_gradient_clip_matches_legacy():
    a=torch.nn.Parameter(torch.ones(3)); b=torch.nn.Parameter(torch.ones(3)); a.grad=torch.tensor([3.,4.,5.]); b.grad=a.grad.clone()
    torch.nn.utils.clip_grad_norm_([a],5.,error_if_nonfinite=True)
    safe_clip_gradients([b],5.,recover_overflow=False)
    assert torch.equal(a.grad,b.grad)


def test_gradient_norm_overflow_recovers_but_infinity_rejected():
    p=torch.nn.Parameter(torch.ones(2)); p.grad=torch.tensor([1e30,-1e30]); safe_clip_gradients([p]); assert torch.linalg.vector_norm(p.grad).item()==pytest.approx(5.)
    p.grad=torch.tensor([float('inf'),1.]);
    with pytest.raises(NumericalTrialError): safe_clip_gradients([p])
    p.grad=torch.tensor([1e30,1e30]);
    with pytest.raises(NumericalTrialError): safe_clip_gradients([p],recover_overflow=False)


def test_retry_budget_and_fatal_errors():
    study=optuna.create_study()
    def objective(t):
        if t.number==0: raise NumericalTrialError('bad gradients')
        if t.number==1: raise optuna.TrialPruned()
        return 1.
    optimize_remaining(study,objective,2)
    assert [t.state.name for t in study.trials]==['FAIL','PRUNED','COMPLETE']
    assert 'bad gradients' in study.trials[0].user_attrs['failure_reason']
    optimize_remaining(study,objective,2)
    assert len(study.trials)==3
    def fatal(t): raise RuntimeError('broken infrastructure')
    with pytest.raises(RuntimeError,match='broken infrastructure'): optimize_remaining(study,fatal,3)
    bad=optuna.create_study()
    with pytest.raises(RuntimeError,match='Too many failed'): optimize_remaining(bad,lambda t: (_ for _ in ()).throw(NumericalTrialError('bad')),2,max_consecutive=2)
    assert len(bad.trials)==2


def test_migration_preserves_sqlite_and_confirmation(tmp_path,monkeypatch):
    expected={'base':'base','parts':'parts','tune_epochs':30,'code':'new','sources':{}}
    old={**expected,'code':migration.LEGACY_CODE};dump(tmp_path/'study_identity.json',old)
    monkeypatch.setattr(migration,'expected_identity',lambda *a:expected)
    monkeypatch.setattr(migration,'environment_record',lambda:{'code':'new'})
    storage=f'sqlite:///{tmp_path/"optuna.sqlite3"}'
    study=optuna.create_study(study_name='lstm_autoencoder',storage=storage,direction='maximize');study.optimize(lambda t:t.suggest_float('a',0,1),n_trials=2)
    dump(tmp_path/'lstm_autoencoder_best.json',{'trial':study.best_trial.number,'params':study.best_params,'value':study.best_value})
    artifact=tmp_path/'confirmation/lstm_autoencoder/trial_0_seed_42.json';dump(artifact,{'original':True}); before=artifact.read_bytes()
    migration.migrate({},tmp_path,{})
    assert read(tmp_path/'study_identity.json')==expected
    assert artifact.read_bytes()==before
    assert read(tmp_path/'migration_backup_v510/study_identity.json')==old
    assert len(optuna.load_study(study_name='lstm_autoencoder',storage=storage).trials)==2
    migration.migrate({},tmp_path,{})


def test_migration_refuses_unknown_identity(tmp_path,monkeypatch):
    old={'base':'different','parts':'p','tune_epochs':30,'code':migration.LEGACY_CODE,'sources':{}};dump(tmp_path/'study_identity.json',old)
    monkeypatch.setattr(migration,'expected_identity',lambda *a:{**old,'base':'expected','code':'new'})
    with pytest.raises(RuntimeError,match='Migration refused'): migration.migrate({},tmp_path,{})
    assert read(tmp_path/'study_identity.json')==old


def test_individual_freeze_then_global_is_stable(tmp_path,monkeypatch):
    identity={'base':'b','parts':'p','tune_epochs':30,'code':'c','sources':{}}
    monkeypatch.setattr(fp,'identity_checked',lambda *a:identity)
    storage=f'sqlite:///{tmp_path/"optuna.sqlite3"}'
    def confirm(m):
        study=optuna.create_study(study_name=m,storage=storage,direction='maximize');study.optimize(lambda t:1.,n_trials=1)
        runs=[{'seed':s,'params':{},'trial':0,'objective':1.,'epochs':50} for s in SEEDS]
        winner={'trial':0,'params':{},'value':1.,'std':0.,'runs':runs,'seeds':list(SEEDS),'epochs':50}
        for r in runs: dump(tmp_path/'confirmation'/m/f'trial_0_seed_{r["seed"]}.json',r)
        dump(tmp_path/'confirmation'/m/'summary.json',{'winner':winner,'candidates':[winner],'study_trial_count':1,'complete_trials':1})
    m=MODELS[0];confirm(m);fp.freeze({},tmp_path,{},100,m)
    before=digest(fp.model_frozen({},tmp_path,{},m))
    with pytest.raises(RuntimeError,match='Global freeze required'): fp.frozen({},tmp_path,{})
    with pytest.raises(RuntimeError,match='missing confirmation summaries'): fp.freeze({},tmp_path,{},100)
    for other in MODELS[1:]:confirm(other)
    fp.freeze({},tmp_path,{},100)
    f=fp.frozen({},tmp_path,{})
    assert f['model_plan_digests'][m]==before
    assert digest(fp.model_frozen({},tmp_path,{},m))==before
    fp.freeze({},tmp_path,{},100)
    with pytest.raises(RuntimeError,match='cannot change'): fp.freeze({},tmp_path,{},101,m)


def test_preparation_worker_classifies_only_explicit_memory_failure():
    import sys,subprocess
    from scania_outliers.infrastructure.worker_process import run_preparation_worker,PreparationMemoryError
    with pytest.raises(PreparationMemoryError):
        run_preparation_worker([sys.executable,'-c','print("java.lang.OutOfMemoryError: Java heap space"); raise SystemExit(1)'])
    with pytest.raises(subprocess.CalledProcessError):
        run_preparation_worker([sys.executable,'-c','print("unknown failure"); raise SystemExit(1)'])
    run_preparation_worker([sys.executable,'-c','print("success")'])


def test_confirmation_reuses_records_and_excludes_invalid_finalist(tmp_path,monkeypatch):
    from scania_outliers.modeling.optimization import selection
    m='usad'; storage=f'sqlite:///{tmp_path/"optuna.sqlite3"}'
    study=optuna.create_study(study_name=m,storage=storage,direction='maximize')
    study.enqueue_trial({'candidate':0});study.enqueue_trial({'candidate':1})
    study.optimize(lambda t:float(2-t.suggest_int('candidate',0,1)),n_trials=2)
    dump(tmp_path/f'{m}_best.json',{'budget':2})
    dump(tmp_path/'selection_cohort.json',['v']);dump(tmp_path/'coverage_reference.json',{'selection_vehicles_at_w5':1})
    meta=tmp_path/'meta.json';dump(meta,{})
    calls=[]
    monkeypatch.setattr(selection,'prepare',lambda *a:({'modeling':{'device':'cpu'}},tmp_path,meta))
    monkeypatch.setattr(selection,'last_windows',lambda *a:(np.ones((1,2,1)),['v']))
    monkeypatch.setattr(selection,'eligible_ids',lambda *a:{'v'})
    def fit(model,p,c,w,parts,seed,epochs,**kw):
        calls.append((p['candidate'],seed))
        if p['candidate']==0: raise NumericalTrialError('unstable')
        return object(),{}
    monkeypatch.setattr(selection,'fit_detector',fit)
    monkeypatch.setattr(selection,'scorer',lambda *a:None)
    monkeypatch.setattr(selection,'synthetic_objective',lambda *a,**kw:(.7,{}))
    for seed in SEEDS: selection.confirm({},tmp_path,{'selection':['v']},[m],50,seed)
    summary=read(tmp_path/'confirmation'/m/'summary.json')
    assert summary['winner']['trial']==1
    assert len(summary['rejected_candidates'])==1
    assert calls==[(0,42),(1,42),(1,123),(1,2026)]
    selection.confirm({},tmp_path,{'selection':['v']},[m],50,42)
    assert len(calls)==4
