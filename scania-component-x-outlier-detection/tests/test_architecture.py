"""Public contracts, command routing, and persistence regression tests."""
import json
from pathlib import Path
import numpy as np
import pytest
import torch
import yaml
from sklearn.ensemble import IsolationForest
from scania_outliers import ScaniaStudy
from scania_outliers.cli import main
from scania_outliers.pipelines.study import MODELS, COMMANDS
from scania_outliers.modeling.strategies import DetectorFactory, DetectorStrategy
from scania_outliers.modeling.training.trainer import BaseNeuralTrainer, AutoencoderTrainer
from scania_outliers.modeling.training.detector_trainers import USADTrainer, AnomalyTransformerTrainer
from scania_outliers.modeling.model_factory import ModelFactory
from scania_outliers.modeling.adapters import compact
from scania_outliers.infrastructure.artifact_repository import ArtifactRepository
from scania_outliers.modeling.optimization import protocol


def test_native_cli_and_facade(tmp_path, capsys, monkeypatch):
    path=tmp_path/'config.yaml'
    path.write_text(yaml.safe_dump({'paths':{'experiments_dir':str(tmp_path)},'study':{'name':'test_study','budget':{'trials':6}}}))
    calls=[]
    def runner(cmd, **kw):
        calls.append(cmd)
        if cmd[1].endswith('run_development_diagnostics.py'):
            repo=ArtifactRepository(tmp_path/'optimized/test_study')
            repo.write('development_diagnostics.json',{})
            repo.path('config.resolved.yaml').write_text(path.read_text())
    study=ScaniaStudy(path,runner=runner)
    monkeypatch.setattr(ScaniaStudy,'_eda_ready',lambda self:self.resolved.exists() and self.repository.exists('development_diagnostics.json'))
    requests=[]
    monkeypatch.setattr(protocol,'execute',requests.append)
    study.tune('usad')
    assert len(calls)==1 and requests[0].model=='usad' and requests[0].trials==6
    study.confirm('usad',seed=123,confirm_epochs=8)
    assert len(calls)==1 and requests[-1].seed==123 and requests[-1].confirm_epochs==8
    assert study.repository.read('stage_manifests/confirm_usad_123.json')['state']=='complete'
    assert main(['status','--config',str(path)])==0
    assert json.loads(capsys.readouterr().out)['eda']
    assert len(COMMANDS)==14
    with pytest.raises(SystemExit): main(['fit','--config',str(path)])
    study.execute('freeze',model='usad')
    assert requests[-1].phase=='freeze' and requests[-1].model=='usad'
    study.migrate()
    assert requests[-1].phase=='migrate'


def test_repository_atomic_and_confined(tmp_path):
    repo=ArtifactRepository(tmp_path)
    repo.write('reports/result.json',{'score':1})
    with pytest.raises(ValueError): repo.write('reports/result.json',{'score':float('nan')})
    assert repo.read('reports/result.json')=={'score':1}
    with pytest.raises(ValueError): repo.path('../outside')
    with pytest.raises(ValueError):
        def fail(path):
            Path(path).write_bytes(b'incomplete')
            raise ValueError('failed writer')
        repo.save_binary('model.pt',fail)
    assert not repo.exists('model.pt')


def test_factory_and_common_training_contract():
    assert DetectorFactory.names()==MODELS
    assert all(isinstance(DetectorFactory.create(m),DetectorStrategy) for m in MODELS)
    assert all(issubclass(t,BaseNeuralTrainer) and t.fit is BaseNeuralTrainer.fit for t in (AutoencoderTrainer,USADTrainer,AnomalyTransformerTrainer))
    assert not DetectorFactory.create('isolation_forest').neural
    with pytest.raises(ValueError): DetectorFactory.create('invalid')


@pytest.mark.parametrize('model',MODELS)
def test_strategy_persistence_matches_scores(model,tmp_path):
    rng=np.random.default_rng(24); X=rng.normal(size=(8,10,3)).astype('float32')
    config={'modeling':{m:{} for m in MODELS}}
    config['modeling']['device']='cpu'
    params={'hidden_dim':16,'latent_dim':8,'num_layers':1,'d_model':16,'n_heads':2,'dim_feedforward':32,'dropout':0.0}
    strategy=DetectorFactory.create(model)
    if strategy.neural:
        config['modeling'][model].update(params)
        torch.manual_seed(42); obj=ModelFactory.create(model,3,10,config)
    else: obj=IsolationForest(n_estimators=5,random_state=42).fit(compact(X))
    expected=strategy.scorer(obj,'cpu')(X)
    strategy.save(obj,tmp_path)
    restored=strategy.load(tmp_path,params,config,{'selected_feature_cols':['a','b','c'],'window_size':10})
    np.testing.assert_allclose(strategy.scorer(restored,'cpu')(X),expected,rtol=0,atol=0)
