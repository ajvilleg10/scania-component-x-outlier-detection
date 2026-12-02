"""Immutable per-detector plans and a global test-access barrier."""
from scania_outliers.infrastructure.identity import read, dump, digest
from scania_outliers.infrastructure.migration import expected_identity
from scania_outliers.modeling.optimization.settings import MODELS, SEEDS, PRIMARY
from scania_outliers.evaluation import hypothesis_tests as ht
import math
import numpy as np


def identity_checked(base,root,parts):
    identity=read(root/'study_identity.json')
    if identity!=expected_identity(base,parts,identity['tune_epochs']):
        raise RuntimeError('Study identity changed; run verified migration if eligible')
    return identity


def _shared(base,root,parts,epochs):
    identity=identity_checked(base,root,parts)
    return {'base_digest':identity['base'],'parts_digest':identity['parts'],
            'source_identity':identity['sources'],'code_identity':identity['code'],
            'seeds':list(SEEDS),'epochs':epochs,'primary_aggregation':PRIMARY,
            'objective':'mean synthetic ROC-AUC on common latest-window selection cohort minus 0.10*(1-relative W5 coverage), confirmed across 3 seeds',
            'test_previously_inspected':True,'tune_epochs':identity['tune_epochs'],
            'hypothesis_protocol':ht.specification()}


def _immutable(path,payload):
    if path.exists():
        if read(path)!=payload: raise RuntimeError(f'Frozen protocol cannot change: {path}')
    else: dump(path,payload)


def _confirmed(root,m):
    import optuna
    path=root/'confirmation'/m/'summary.json'
    if not path.exists(): raise RuntimeError(f'Missing confirmation summary: {m}. Complete tune and confirm for seeds {SEEDS}.')
    summary=read(path); study=optuna.load_study(study_name=m,storage=f'sqlite:///{root / "optuna.sqlite3"}')
    if summary['study_trial_count']!=len(study.trials) or summary['complete_trials']!=sum(t.state.name=='COMPLETE' for t in study.trials):
        raise RuntimeError(f'Repeat confirmation after changing tuning study: {m}')
    winner=summary['winner']; runs=winner['runs']
    trial=next((t for t in study.trials if t.number==winner['trial']),None)
    if trial is None or trial.state.name!='COMPLETE' or trial.params!=winner['params']:
        raise RuntimeError(f'Confirmation winner does not match completed Optuna trial: {m}')
    if winner!=max(summary['candidates'],key=lambda r:(r['value'],-r['std'],-r['trial'])):
        raise RuntimeError(f'Confirmation winner is inconsistent: {m}')
    if not np.isclose(winner['value'],np.mean([r['objective'] for r in runs])):
        raise RuntimeError(f'Confirmation mean is inconsistent: {m}')
    if sorted(r['seed'] for r in runs)!=sorted(SEEDS) or any(r['params']!=winner['params'] or r['trial']!=winner['trial'] or not math.isfinite(r['objective']) for r in runs):
        raise RuntimeError(f'Invalid confirmation winner: {m}')
    for r in runs:
        if read(path.parent/f"trial_{r['trial']}_seed_{r['seed']}.json")!=r:
            raise RuntimeError(f'Confirmation artifact differs: {m}/{r["seed"]}')
    return winner


def freeze(base,root,parts,epochs,model=None):
    shared=_shared(base,root,parts,epochs)
    models=(model,) if model else MODELS
    missing=[m for m in models if not (root/'confirmation'/m/'summary.json').exists()]
    if missing: raise RuntimeError('Freeze blocked; missing confirmation summaries: '+', '.join(missing))
    if (root/'test_identity.json').exists() and not (root/'frozen.json').exists(): raise RuntimeError('Test already accessed without global plan')
    winners={m:_confirmed(root,m) for m in models}
    if (root/'frozen.json').exists():
        f=frozen(base,root,parts)
        if any(f['models'][m]!=winners[m] for m in models) or f['epochs']!=epochs: raise RuntimeError('Global freeze cannot change')
        return
    plans={m:{**shared,'models':{m:winners[m]}} for m in models}
    # Preflight all existing locks before writing any new ones.
    for m,plan in plans.items():
        path=root/'frozen_models'/f'{m}.json'
        if path.exists() and read(path)!=plan: raise RuntimeError(f'Frozen model cannot change: {m}')
    for m,plan in plans.items(): _immutable(root/'frozen_models'/f'{m}.json',plan)
    if model is None:
        _immutable(root/'frozen.json',{**shared,'models':winners,'model_plan_digests':{m:digest(plan) for m,plan in plans.items()}})


def frozen(base,root,parts):
    if not (root/'frozen.json').exists(): raise RuntimeError('Global freeze required before opening test; complete all confirmations and run freeze')
    f=read(root/'frozen.json')
    shared=_shared(base,root,parts,f['epochs'])
    if any(f.get(k)!=v for k,v in shared.items()): raise RuntimeError('Frozen config or validation split changed')
    if set(f['models'])!=set(MODELS): raise RuntimeError('Incomplete global freeze')
    if set(f.get('model_plan_digests',{}))!=set(MODELS): raise RuntimeError('Incomplete frozen model digests')
    for m,expected in f['model_plan_digests'].items():
        plan=model_frozen(base,root,parts,m)
        if digest(plan)!=expected or plan['models'][m]!=f['models'][m] or plan['epochs']!=f['epochs']: raise RuntimeError(f'Model lock differs: {m}')
    return f


def model_frozen(base,root,parts,m):
    path=root/'frozen_models'/f'{m}.json'
    if not path.exists():
        raise RuntimeError(f'Freeze required for {m}; run freeze --model={m}')
    f=read(path); shared=_shared(base,root,parts,f['epochs'])
    if any(f.get(k)!=v for k,v in shared.items()) or set(f['models'])!={m}: raise RuntimeError(f'Invalid frozen model: {m}')
    return f
