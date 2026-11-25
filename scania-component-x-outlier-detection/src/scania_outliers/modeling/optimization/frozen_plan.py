"""Freeze and verify the immutable experimental plan."""
from scania_outliers.infrastructure.identity import read, dump, digest, code_identity
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.preprocessing.preparation import config_for
from scania_outliers.modeling.optimization.settings import MODELS, SEEDS, PRIMARY
from scania_outliers.evaluation import hypothesis_tests as ht

def freeze(base,root,parts,epochs):
    identity=read(root/'study_identity.json')
    if identity['base']!=digest(base) or identity['parts']!=digest(parts) or identity['code']!=code_identity() or identity['sources']!=raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'})): raise RuntimeError('Study identity changed before freeze')
    best={m:read(root/'confirmation'/m/'summary.json')['winner'] for m in MODELS}
    import optuna
    for m in MODELS:
        summary=read(root/'confirmation'/m/'summary.json'); study=optuna.load_study(study_name=m,storage=f'sqlite:///{root / "optuna.sqlite3"}')
        if summary['study_trial_count']!=len(study.trials) or summary['complete_trials']!=sum(t.state.name=='COMPLETE' for t in study.trials): raise RuntimeError('Repeat confirmation after changing tuning study')
    payload={'base_digest':digest(base),'parts_digest':digest(parts),'source_identity':raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'})),'code_identity':code_identity(),'models':best,'seeds':list(SEEDS),'epochs':epochs,'primary_aggregation':PRIMARY,'objective':'mean synthetic ROC-AUC on common latest-window selection cohort minus 0.10*(1-relative W5 coverage), confirmed across 3 seeds','test_previously_inspected':True,'tune_epochs':identity['tune_epochs'],'hypothesis_protocol':ht.specification()}
    path=root/'frozen.json'
    if path.exists() and read(path)!=payload: raise RuntimeError('Frozen protocol already exists; use a new study directory')
    dump(path,payload)


def frozen(base,root,parts):
    f=read(root/'frozen.json')
    if f['base_digest']!=digest(base) or f['parts_digest']!=digest(parts) or f['code_identity']!=code_identity() or f['source_identity']!=raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'})): raise RuntimeError('Frozen config or validation split changed')
    return f
