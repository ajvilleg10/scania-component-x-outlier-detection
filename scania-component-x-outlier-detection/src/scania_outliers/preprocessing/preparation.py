"""Configuration-aware preparation and bounded Gold cache."""
import copy, shutil, subprocess, sys
from pathlib import Path
import yaml
from scania_outliers.infrastructure.identity import digest, code_identity, read
from scania_outliers.infrastructure.run_state import preparation_fingerprint

def config_for(base, p, development=True):
    c=copy.deepcopy(base); c['project']['version']='5.0.0'; c['execution']['development_only']=development
    c['windowing'].update(window_size=p['window_size'],stride=p['stride'])
    c['preprocessing']['add_delta_time_feature']=p['delta']
    c['preprocessing']['scaling_method']=p.get('scaler','scalar_robust')
    c['preprocessing']['counter_representation']=p.get('representation',base['preprocessing'].get('counter_representation','levels'))
    c['preprocessing']['use_histogram_proportions']=p.get('histogram_proportions',False)
    if p.get('clip','none')!='none' or p.get('scaler','scalar_robust')!='scalar_robust': raise ValueError('Only robust scaling without clipping is allowed')
    c['preprocessing']['approximate_quantile_relative_error']=.001
    return c


def prepare(base, p, root, detail=False):
    c=config_for(base,p,True); c.setdefault('reporting',{})['preprocessing_detail']=detail; key=digest({'pre':c['preprocessing'],'window':c['windowing'],'mode':c['execution'],'dataset':c['dataset'],'code':code_identity(),'detail':detail})
    run='prep_'+key; c['paths']['processed_dir']=str(root/'cache'/key); c['paths']['experiments_dir']=str(root/'preparation_runs')
    path=root/'configs'/f'{key}.yaml'; path.parent.mkdir(parents=True,exist_ok=True); path.write_text(yaml.safe_dump(c,sort_keys=False))
    folder=Path(c['paths']['processed_dir']); marker=folder/'manifests'/'active_preparation.json'
    expected=preparation_fingerprint(c,run)
    splits=['train','validation']
    def ready():
        try:
            return (read(marker).get('fingerprint')==expected
                    and bool(read(folder/'metadata'/'preprocessing_metadata.json')['selected_feature_cols'])
                    and all((folder/'windows'/s/'_SUCCESS').is_file() and any(p.stat().st_size>0 for p in (folder/'windows'/s).glob('*.parquet')) for s in splits))
        except (OSError, ValueError, KeyError, TypeError):
            return False
    if not ready():
        marker.unlink(missing_ok=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve().parents[3]/'main.py'),'--config',str(path),'--stage','preprocess','--run-id',run],check=True)
        if not ready(): raise RuntimeError('Preparation ended without complete Parquet artifacts')
    else:
        print(f'[CACHED] Preparation {key}: verified Parquet outputs.',flush=True)
    # Bounded persistent cache; never remove the candidate currently in use.
    marker.touch()
    limit=int(base.get('optimization',{}).get('cache_entries',2))
    others=sorted([p for p in (root/'cache').iterdir() if p.is_dir() and p!=folder],key=lambda p:p.stat().st_mtime,reverse=True)
    for old in others[max(0,limit-1):]: shutil.rmtree(old)
    folder.touch()
    return c,folder/'windows',folder/'metadata'/'preprocessing_metadata.json' 
