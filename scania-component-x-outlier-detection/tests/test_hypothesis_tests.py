import numpy as np
from scania_outliers.evaluation import hypothesis_tests as h
from scania_outliers.modeling.optimization.protocol import synthetic_objective

def test_holm():
    assert np.allclose(h.holm([.03,.001,.02]),[.04,.003,.04])

def test_controls_capture_paired():
    x=np.zeros((6,5,3),dtype=np.float32); paired={}
    synthetic_objective(lambda z:(z*z).mean((1,2)),x,seed=h.CONTROL_SEED,paired=paired)
    assert set(paired)==set(h.CONDITIONS)|{'correlation_break'}
    assert all(len(v)==6 for v in paired.values())
    assert all(np.all(np.asarray(paired[k])>0) for k in h.CONDITIONS)

def test_contrasts_positive_and_negative():
    seeds=[42,123,2026]; ref={str(i):i//20 for i in range(100)}; rows={}; controls={}
    for m in h.MODELS:
        for s in seeds:
            rows[m,s]=[{'vehicle_id':v,'last_window_score':float(-c if m=='lstm_autoencoder' else c),'y_true':int(c>0)} for v,c in ref.items()]
            controls[m,s]=[{'vehicle_id':v,'deltas':{k:1. for k in (*h.CONDITIONS,'correlation_break')}} for v,c in ref.items() if c==0]
    result=h.contrasts(rows,controls,ref,seeds,set(ref),B=249)
    assert len(result['contrasts'])==10
    assert all(v['supported'] for v in result['decisions'].values())
    assert next(r for r in result['contrasts'] if r['hypothesis']=='H3' and r['model']=='lstm_autoencoder')['supported']==False
    for rr in controls.values():
        for r in rr: r['deltas']={k:0. for k in r['deltas']}
    result=h.contrasts(rows,controls,ref,seeds,set(ref),B=99)
    assert not result['decisions']['H1']['supported']

def test_constant_statistic_and_undefined():
    assert h.bootstrap_stat(lambda ix:0.,10,20,42)['p_raw']==1
    assert h.bootstrap_stat(lambda ix:float('nan'),10,20,42)['status']=='undefined statistic'
