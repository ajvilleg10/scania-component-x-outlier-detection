import json
from pathlib import Path
import pandas as pd
import pytest
import yaml
from scania_outliers.cli import main
from scania_outliers.reporting.study_reports import final_report, optimization_report


def test_status_and_model_guard(tmp_path,capsys):
    path=tmp_path/'config.yaml';path.write_text(yaml.safe_dump({'paths':{'experiments_dir':str(tmp_path)}}))
    assert main(['status','--config',str(path)])==0
    status=json.loads(capsys.readouterr().out);assert not status['eda'] and len(status['models'])==4
    with pytest.raises(SystemExit):main(['tune','--config',str(path)])


def test_optimization_report(tmp_path):
    import optuna
    study=optuna.create_study(direction='maximize',sampler=optuna.samplers.RandomSampler(seed=42))
    study.optimize(lambda t:t.suggest_float('x',0,1)+t.suggest_int('y',1,3),n_trials=5)
    optimization_report(study,tmp_path)
    assert (tmp_path/'history.png').stat().st_size>0
    assert len(pd.read_csv(tmp_path/'trials.csv'))==5


def test_final_report(tmp_path):
    rows=[{'vehicle_id':str(i),'y_true':int(i>=3),'last_window_score':i/5} for i in range(6)]
    models=['lstm_autoencoder','usad'];metrics=[]
    for model in models:
        d=tmp_path/'final'/model/'42';d.mkdir(parents=True)
        (d/'test_vehicle_scores.json').write_text(json.dumps(rows));(d/'fit.json').write_text(json.dumps({'thresholds':{'last_window_score':.5}}))
        metrics.append({'model':model,'seed':42,**dict.fromkeys(['average_precision','roc_auc','f1_score','precision','recall','coverage'],.9)})
    pd.DataFrame(metrics).to_csv(tmp_path/'final_metrics_by_seed.csv',index=False)
    contrasts=[{'hypothesis':h,'model':models[0],'estimate':.3,'ci95':[.1,.5]} for h in ['H1','H2','H3']]
    (tmp_path/'hypothesis_tests.json').write_text(json.dumps({'contrasts':contrasts}));pd.DataFrame(contrasts).to_csv(tmp_path/'hypothesis_tests.csv',index=False);pd.DataFrame([{'hypothesis':h,'supported':True} for h in ['H1','H2','H3']]).to_csv(tmp_path/'hypothesis_decisions.csv',index=False)
    out=final_report(tmp_path);assert (out/'report.html').is_file() and (out/'figures/H3_effects.png').stat().st_size>0 and (out/'figures/pr_42.png').stat().st_size>0
