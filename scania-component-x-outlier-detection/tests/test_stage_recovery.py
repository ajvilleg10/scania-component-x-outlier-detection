import pytest
import yaml
from scania_outliers.pipelines.study import ScaniaStudy

def study_at(tmp_path):
    p=tmp_path/'config.yaml';p.write_text(yaml.safe_dump({'paths':{'experiments_dir':str(tmp_path)}}))
    return ScaniaStudy(p)

def test_failure_and_retry(tmp_path,monkeypatch):
    study=study_at(tmp_path); calls=[]
    def failing(**kw):
        calls.append(1)
        study.repository.write('partial.json',{})
        raise RuntimeError('simulated failure')
    monkeypatch.setattr(study,'_validate',failing)
    with pytest.raises(RuntimeError):study.validate()
    assert study.status()['stage_states']['validate']['state']=='failed'
    monkeypatch.setattr(study,'_validate',lambda **kw:calls.append(2))
    study.validate()
    assert calls==[1,2]
    assert study.status()['stage_states']['validate']['state']=='complete'
    assert study.status()['stage_states']['validate']['previous_state']=='failed'

def test_partial_eda_not_cached(tmp_path,monkeypatch):
    study=study_at(tmp_path)
    study.repository.write('development_diagnostics.json',{})
    study.resolved.write_text(study.config_path.read_text())
    calls=[]
    monkeypatch.setattr(study,'_call',lambda *args:calls.append(args))
    with pytest.raises(RuntimeError,match='required artifacts'):study.eda()
    assert len(calls)==1
    assert study.status()['stage_states']['eda']['state']=='failed'

def test_interruption_and_cached(tmp_path,monkeypatch):
    study=study_at(tmp_path)
    study.repository.write('stage_manifests/eda.json',{'state':'running'})
    assert study.status()['stage_states']['eda']['state']=='unconfirmed_running'
    monkeypatch.setattr(study,'_eda_ready',lambda:True)
    study.eda()
    assert study.status()['stage_states']['eda']['state']=='cached'
    assert study.status()['stage_states']['eda']['previous_state']=='running'
