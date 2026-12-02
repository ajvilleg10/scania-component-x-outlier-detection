"""Final model fit and threshold calibration before opening test."""
import numpy as np
from scania_outliers.infrastructure.identity import read, dump, digest, environment_record
from scania_outliers.modeling.optimization.frozen_plan import model_frozen
from scania_outliers.modeling.optimization.settings import AGG
from scania_outliers.preprocessing.preparation import prepare
from scania_outliers.modeling.detector_service import fit_detector, scorer
from scania_outliers.modeling.strategies import DetectorFactory
from scania_outliers.modeling.adapters import last_windows
from scania_outliers.evaluation.inference import score_rows
from scania_outliers.evaluation.threshold import best_f1_threshold
from scania_outliers.evaluation.synthetic_proxy import synthetic_objective

def train_final(base,root,parts,models,selected_seed=None):
    for m in models:
        f=model_frozen(base,root,parts,m)
        p=f['models'][m]['params']; selected=[s for s in f['seeds'] if selected_seed is None or s==selected_seed]
        if all(fit_ready(root/'final'/m/str(s),m) for s in selected):
            if any(read(root/'final'/m/str(s)/'fit.json')['frozen_digest']!=digest(f) for s in selected):raise RuntimeError('Stale fitted model')
            print(f'[CACHED] {m}: completed fit artifacts found.',flush=True)
            continue
        if (root/'test_identity.json').exists(): raise RuntimeError('Incomplete fit after test access; restore verified artifacts, do not retrain retrospectively')
        c,w,meta=prepare(base,p,root,detail=True)
        for seed in f['seeds']:
            if selected_seed is not None and seed!=selected_seed: continue
            d=root/'final'/m/str(seed); d.mkdir(parents=True,exist_ok=True)
            if fit_ready(d,m):
                if read(d/'fit.json')['frozen_digest']!=digest(f): raise RuntimeError('Stale fitted model')
                continue
            obj,hist=fit_detector(m,p,c,w,parts,seed,f['epochs'],checkpoint_path=d/'resume.pt'); score=scorer(m,obj,c['modeling']['device'])
            cal=score_rows(w/'validation',score,parts['calibration'],config=c); thresholds={}
            for a in AGG:
                y=np.array([r['y_true'] for r in cal]); s=np.array([r[a] for r in cal]);
                if len(np.unique(y))!=2: raise ValueError('Calibration requires both classes')
                thresholds[a]=best_f1_threshold(y,s)
            DetectorFactory.create(m).save(obj, d)
            X,_=last_windows(w/'validation',[r['vehicle_id'] for r in cal if r['y_true']==0],512)
            _,control=synthetic_objective(score,X,seed=1771,metadata=read(meta))
            dump(d/'calibration_scores.json',cal)
            if m!='isolation_forest':
                from scania_outliers.reporting.visualization import save_training_history_plot
                save_training_history_plot(hist,d/'training_loss.png',m)
            dump(d/'fit.json',{'history':hist,'thresholds':thresholds,'metadata':read(meta),'control':control,'calibration_vehicles':len(cal),'frozen_digest':digest(f),'environment':environment_record(),'params':p,'seed':seed})
            (d/'resume.pt').unlink(missing_ok=True)


def fit_ready(d, model):
    names=['fit.json','calibration_scores.json','model.joblib' if model=='isolation_forest' else 'model.pt']
    if model!='isolation_forest': names.append('training_loss.png')
    try:
        return all((d/n).is_file() and (d/n).stat().st_size>0 for n in names) and bool(read(d/'fit.json')['thresholds']) and bool(read(d/'calibration_scores.json'))
    except (OSError, ValueError, KeyError, TypeError):
        return False
