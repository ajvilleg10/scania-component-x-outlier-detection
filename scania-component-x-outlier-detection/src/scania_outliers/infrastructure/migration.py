"""Explicit, narrow upgrade from the distributed v5.1.0 release.
Never changes Optuna trials, model weights, or previous confirmation records.
"""
import math
import sqlite3
from scania_outliers.infrastructure.identity import read, dump, digest, code_identity, environment_record
from scania_outliers.infrastructure.run_state import raw_source_identity

LEGACY_CODE='40481312e505ea687a34'

def expected_identity(base, parts, epochs):
    from scania_outliers.preprocessing.preparation import config_for
    return {'base':digest(base),'parts':digest(parts),'tune_epochs':epochs,'code':code_identity(),
            'sources':raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'}))}

def migrate(base, root, parts):
    import optuna
    path=root/'study_identity.json'
    if not path.exists():
        print('[MIGRATION] No existing tuning identity; no migration required.',flush=True)
        return
    old=read(path); new=expected_identity(base,parts,old['tune_epochs'])
    if old==new:
        print('[MIGRATION] Current study identity already verified.',flush=True); return
    if old != {**new,'code':LEGACY_CODE}:
        raise RuntimeError('Migration refused: source, configuration, split or previous release identity differs')
    if any((root/n).exists() for n in ('frozen.json','test_identity.json','final_summary.json','final','frozen_models')):
        raise RuntimeError('Migration refused: frozen/final/test artifacts exist; restore original release for those results')
    if not (root/'optuna.sqlite3').is_file(): raise RuntimeError('Missing previous Optuna database')
    storage=f'sqlite:///{root / "optuna.sqlite3"}'
    counts={}
    for summary in optuna.get_all_study_summaries(storage=storage):
        study=optuna.load_study(study_name=summary.study_name,storage=storage)
        if any(t.state.name=='RUNNING' for t in study.trials):
            raise RuntimeError('Migration refused: RUNNING trial exists; stop previous process and reconcile using original release')
        counts[summary.study_name]={state:sum(t.state.name==state for t in study.trials) for state in ('COMPLETE','PRUNED','FAIL','WAITING')}
        for t in study.trials:
            if t.state.name=='COMPLETE' and (t.value is None or not math.isfinite(t.value)):
                raise RuntimeError('Migration refused: nonfinite completed objective')
        # Verify published best record against the unchanged database.
        best=root/f'{summary.study_name}_best.json'
        if best.exists():
            record=read(best); trial=study.best_trial
            if record['trial']!=trial.number or record['params']!=trial.params or record['value']!=trial.value:
                raise RuntimeError('Migration refused: best record differs from Optuna')
    # All successful paths use the original objectives, architecture and search space.
    # Only finite-gradient norm overflow fallback / invalid trial handling changes.
    # Non-LSTM in-progress checkpoints are not silently relabelled.
    if any(x.parent.name!='lstm_autoencoder' for x in (root/'confirmation').glob('*/*.pt')):
        raise RuntimeError('Migration refused: pending non-LSTM checkpoint; archive separately after review')
    archive=root/'migration_v510_v511.json'
    record={'previous_identity':old,'new_identity':new,'trial_counts':counts,
            'previous_environment':read(root/'environment.json') if (root/'environment.json').exists() else None,
            'environment':environment_record(),'scope':'numerical safety and orchestration only; same data, split, loss and search space'}
    if archive.exists():
        previous=read(archive)
        if previous['previous_identity']!=old or previous['new_identity']!=new: raise RuntimeError('Conflicting migration record')
    else: dump(archive,record)
    backup=root/'migration_backup_v510'; backup.mkdir(exist_ok=True)
    if not (backup/'optuna.sqlite3').exists():
        target=backup/'optuna.sqlite3.tmp'
        with sqlite3.connect(root/'optuna.sqlite3') as src, sqlite3.connect(target) as dst:
            src.backup(dst)
        target.replace(backup/'optuna.sqlite3')
    dump(backup/'study_identity.json',old)
    dump(path,new)
    print('[MIGRATION] Verified original identity and Optuna records; retained existing artifacts.',flush=True)
