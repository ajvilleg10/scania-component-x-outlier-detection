"""Configuration-aware preparation and bounded Gold cache."""
import copy, shutil, sys
from pathlib import Path
import yaml
from scania_outliers.infrastructure.identity import digest, read
from scania_outliers.infrastructure.migration import LEGACY_CODE as PREPARATION_CODE
from scania_outliers.infrastructure.worker_process import run_preparation_worker
from scania_outliers.infrastructure.run_state import preparation_fingerprint, raw_source_identity
from scania_outliers.infrastructure.parquet_io import parquet_ready, local_window_mirror

def config_for(base, p, development=True):
    c=copy.deepcopy(base); c['project']['version']='5.1.0'; c['execution']['development_only']=development
    c['windowing'].update(window_size=p['window_size'],stride=p['stride'])
    c['preprocessing']['add_delta_time_feature']=p['delta']
    c['preprocessing']['scaling_method']=p.get('scaler','scalar_robust')
    c['preprocessing']['counter_representation']=p.get('representation',base['preprocessing'].get('counter_representation','levels'))
    c['preprocessing']['use_histogram_proportions']=p.get('histogram_proportions',False)
    if p.get('clip','none')!='none' or p.get('scaler','scalar_robust')!='scalar_robust': raise ValueError('Only robust scaling without clipping is allowed')
    c['preprocessing']['approximate_quantile_relative_error']=.001
    return c


def prepare(base, p, root, detail=False):
    c=config_for(base,p,True); c.setdefault('reporting',{})['preprocessing_detail']=detail; key=digest({'pre':c['preprocessing'],'window':c['windowing'],'mode':c['execution'],'dataset':c['dataset'],'spark':c['spark'],'raw':raw_source_identity(c),'code':PREPARATION_CODE,'detail':detail})
    # Window length affects debug vehicle eligibility, but not full-study features.
    feature_key=digest({'pre':c['preprocessing'],'mode':c['execution'],
                        'dataset':c['dataset'],'spark':c['spark'],'raw':raw_source_identity(c),
                        'seed':c['project']['seed'],'code':PREPARATION_CODE,'detail':detail,
                        'debug_window':c['windowing']['window_size'] if c['execution'].get('mode')=='debug' else None})
    c['paths']['feature_cache_dir']=str(root/'feature_cache'/feature_key)
    run='prep_'+key; c['paths']['processed_dir']=str(root/'cache'/key); c['paths']['experiments_dir']=str(root/'preparation_runs')
    path=root/'configs'/f'{key}.yaml'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(yaml.safe_dump(c,sort_keys=False))
    folder=Path(c['paths']['processed_dir']); marker=folder/'manifests'/'active_preparation.json'
    expected=preparation_fingerprint(c,run)
    splits=['train','validation']
    def ready():
        try:
            return (read(marker).get('fingerprint')==expected
                    and bool(read(folder/'metadata'/'preprocessing_metadata.json')['selected_feature_cols'])
                    and all(parquet_ready(folder/'windows'/s) for s in splits))
        except (OSError, ValueError, KeyError, TypeError):
            return False
    if not ready():
        marker.unlink(missing_ok=True)
        from scania_outliers.infrastructure.parquet_io import clear_local_window_mirror
        clear_local_window_mirror(folder/'windows')
        run_preparation_worker([sys.executable,str(Path(__file__).resolve().parents[3]/'main.py'),'--config',str(path),'--stage','preprocess','--run-id',run])
        if not ready(): raise RuntimeError('Preparation ended without complete Parquet artifacts')
    else:
        print(f'[CACHED] Preparation {key}: verified Parquet outputs.',flush=True)
    # Bounded persistent cache; never remove the candidate currently in use.
    marker.touch()
    limit=int(base.get('optimization',{}).get('cache_entries',2))
    others=sorted([p for p in (root/'cache').iterdir() if p.is_dir() and p!=folder],key=lambda p:p.stat().st_mtime,reverse=True)
    for old in others[max(0,limit-1):]: shutil.rmtree(old)
    folder.touch()
    feature_folder=Path(c['paths']['feature_cache_dir'])
    if feature_folder.exists():
        feature_folder.touch()
        feature_limit=max(1,int(base.get('optimization',{}).get('feature_cache_entries',4)))
        old_features=sorted((p for p in feature_folder.parent.iterdir() if p.is_dir() and p!=feature_folder),key=lambda p:p.stat().st_mtime,reverse=True)
        for old in old_features[feature_limit-1:]: shutil.rmtree(old)
    return c,local_window_mirror(folder/'windows'),folder/'metadata'/'preprocessing_metadata.json' 
