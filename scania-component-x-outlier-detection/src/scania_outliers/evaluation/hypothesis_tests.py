"""Predeclared vehicle-level contrasts for the three TFM hypotheses.

Inference is conditional on the frozen fitted models and the observed vehicle
population. Seeds are repeated fits, not independent vehicles.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import average_precision_score

MODELS = ('lstm_autoencoder', 'usad', 'anomaly_transformer', 'isolation_forest')
CONDITIONS = tuple(f'{kind}_{mag}' for mag in (1., 3., 5.) for kind in ('spike','shift','drift'))
CONTROL_SEED = 271828
CONTROL_LIMIT = 512
ALPHA = .05

def specification():
    return {'primary_score':'last_window_score','alpha':ALPHA,'bootstrap_replicates':1000,
            'control_seed':CONTROL_SEED,'control_limit':CONTROL_LIMIT,'control_population':'test class_label=0, latest window, deterministic vehicle sample',
            'control_conditions':list(CONDITIONS),'correlation_break':'descriptive only',
            'multiplicity':'Holm across all 10 elementary one-sided contrasts',
            'H1_rule':'all four detector contrasts significant and positive',
            'H2_rule':'at least one of USAD or Anomaly Transformer significant and positive versus LSTM',
            'H3_rule':'at least one detector significant and positive; report each detector',
            'seed_estimand':'mean of seed-specific statistics, same vehicle resample across seeds',
            'p_value_method':'centered nonparametric bootstrap, one-sided, plus-one correction',
            'confidence_interval':'two-sided percentile 95%, unadjusted',
            'test_history':'test was examined before protocol fixation; not a historically blind holdout'}

def holm(pvalues):
    p=np.asarray(pvalues,dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p<0)|(p>1)): raise ValueError('Invalid p-values')
    order=np.argsort(p,kind='stable'); out=np.empty_like(p)
    out[order]=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out.tolist()

def bootstrap_stat(stat, n, B, seed, strata=None):
    if B<1 or n<2: raise ValueError('At least two vehicles and one bootstrap replicate required')
    obs=float(stat(np.arange(n)))
    empty={'estimate':None,'ci95':None,'p_raw':1.,'n_vehicles':n,'valid_replicates':0,'status':'undefined statistic'}
    if not np.isfinite(obs): return empty
    rng=np.random.default_rng(seed)
    groups=[np.arange(n)] if strata is None else [np.flatnonzero(strata==k) for k in np.unique(strata)]
    values=[]
    for _ in range(B):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]); v=float(stat(ix))
        if np.isfinite(v): values.append(v)
    if len(values)<.95*B: return {**empty,'estimate':obs,'valid_replicates':len(values),'status':'too many undefined bootstrap replicates'}
    v=np.asarray(values); p=(1+np.count_nonzero(v-obs>=obs))/(len(v)+1)
    return {'estimate':obs,'ci95':np.quantile(v,[.025,.975]).tolist(),'p_raw':float(p),'n_vehicles':n,'valid_replicates':len(v),'status':'ok'}

def _rho(y,s):
    a=rankdata(y); b=rankdata(s); a-=a.mean(); b-=b.mean()
    den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a,b)/den) if den>0 else float('nan')

def contrasts(all_rows, controls, ref, seeds, common, B=1000):
    """All comparisons paired by vehicle; no test-time model or score selection."""
    if set(all_rows)!=set((m,s) for m in MODELS for s in seeds) or set(controls)!=set(all_rows): raise ValueError('Missing final detector/seed results')
    rows=[]
    def add(h,m,stat,n,seed,strata=None,**extra):
        rows.append({'hypothesis':h,'model':m,**bootstrap_stat(stat,n,B,seed,strata),**extra})
    for m in MODELS:
        maps=[]
        for s in seeds:
            rr=controls[m,s]; mp={r['vehicle_id']:r for r in rr}
            if len(mp)!=len(rr) or any(ref.get(v)!=0 for v in mp): raise ValueError('H1 controls require unique negative reference vehicles')
            maps.append(mp)
        ids=sorted(set.intersection(*(set(mp) for mp in maps)))
        if len(ids)<2: raise ValueError(f'Insufficient H1 vehicles: {m}')
        # Mean of nine prespecified perturbations per vehicle and seed.
        arr=np.array([[np.mean([mp[v]['deltas'][k] for k in CONDITIONS]) for v in ids] for mp in maps])
        if not np.isfinite(arr).all(): raise ValueError('Nonfinite control differences')
        add('H1',m,lambda ix:arr[:,ix].mean(),len(ids),614, seed_estimates=arr.mean(axis=1).tolist(),
            condition_mean_deltas={k:float(np.mean([[mp[v]['deltas'][k] for v in ids] for mp in maps])) for k in (*CONDITIONS,'correlation_break')})
    ids=sorted(common); classes=np.array([ref[v] for v in ids]); y=(classes>0).astype(int)
    if len(np.unique(y))<2: raise ValueError('Common test cohort requires both reference classes')
    scores={}
    for key,rr in all_rows.items():
        mp={r['vehicle_id']:r for r in rr}
        if len(mp)!=len(rr): raise ValueError('Duplicate vehicle scores')
        scores[key]=np.array([mp[v]['last_window_score'] for v in ids],dtype=float)
        if not np.isfinite(scores[key]).all(): raise ValueError('Nonfinite vehicle scores')
    for m in ('usad','anomaly_transformer'):
        def apdiff(ix): return np.mean([average_precision_score(y[ix],scores[m,s][ix])-average_precision_score(y[ix],scores['lstm_autoencoder',s][ix]) for s in seeds])
        add('H2',m,apdiff,len(ids),615,y,reference='lstm_autoencoder',seed_estimates=[float(average_precision_score(y,scores[m,s])-average_precision_score(y,scores['lstm_autoencoder',s])) for s in seeds])
    for m in MODELS:
        def rho(ix): return np.mean([_rho(classes[ix],scores[m,s][ix]) for s in seeds])
        estimates=[_rho(classes,scores[m,s]) for s in seeds]
        add('H3',m,rho,len(ids),616,seed_estimates=[float(v) if np.isfinite(v) else None for v in estimates])
    for r,p in zip(rows,holm([r['p_raw'] for r in rows])):
        r['p_holm']=p; r['supported']=bool(r['status']=='ok' and r['estimate'] is not None and r['estimate']>0 and p<ALPHA)
    decisions={h:{'supported':(all if h=='H1' else any)(r['supported'] for r in rows if r['hypothesis']==h),'rule':specification()[h+'_rule']} for h in ('H1','H2','H3')}
    return {'protocol':specification(),'bootstrap_replicates':B,'seeds':list(seeds),'common_test_vehicles':len(ids),'contrasts':rows,'decisions':decisions}
