"""Controlled perturbation proxy shared by selection and independent controls."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scania_outliers.evaluation.positive_control import inject_spikes, inject_level_shifts, inject_drift, inject_correlation_break

def synthetic_objective(score,X,seed=811,metadata=None,paired=None):
    """Paired proxy in transformed feature space; not labelled SCANIA anomalies.

    The primary criterion averages spike, shift and drift AUC across magnitudes.
    A marginal-preserving correlation break is reported separately because it can be
    a no-op for constant channels or a detector using mean/std summaries.
    """
    clean=score(X); result={}
    cols=(metadata or {}).get('source_feature_cols',[])
    sensor_idx=[j for j in range(X.shape[2]) if not cols or (cols[j]!=(metadata or {}).get('delta_time_feature') and not cols[j].endswith(('__reset','__rate','__increment','__proportion')))]
    if not sensor_idx: raise ValueError('No operational channels for positive control')
    def evaluate(name,altered_sensor,primary=True):
        perturb=X.copy(); perturb[:,:,sensor_idx]=altered_sensor
        altered=score(perturb)
        if not np.isfinite(clean).all() or not np.isfinite(altered).all(): raise FloatingPointError("Nonfinite positive control scores")
        if paired is not None: paired[name]=(altered-clean).tolist()
        y=np.r_[np.zeros(len(clean)),np.ones(len(clean))]; ss=np.r_[clean,altered]
        result[name]={'auc':float(roc_auc_score(y,ss)), 'ap':float(average_precision_score(y,ss)), 'paired_increase':float(np.mean(altered>clean)), 'changed_fraction':float(np.mean(np.any(perturb!=X,axis=(1,2)))), 'selection_component':primary}
    inputs=X[:,:,sensor_idx]
    for magnitude in (1.,3.,5.):
        for name,fn in [('spike',inject_spikes),('shift',inject_level_shifts),('drift',inject_drift)]:
            evaluate(f'{name}_{magnitude}',fn(inputs,seed=seed,magnitude_std=magnitude))
    evaluate('correlation_break',inject_correlation_break(inputs,seed=seed),False)
    return float(np.mean([r['auc'] for r in result.values() if r['selection_component']])),result
