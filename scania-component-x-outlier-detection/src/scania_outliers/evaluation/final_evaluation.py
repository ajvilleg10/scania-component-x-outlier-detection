"""Frozen test inference, common-cohort metrics and confirmatory contrasts."""
import shutil, subprocess, sys
from pathlib import Path
import numpy as np
import yaml
from sklearn.metrics import roc_auc_score
from scania_outliers.infrastructure.identity import read, dump, digest
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.data.partitions import labels
from scania_outliers.preprocessing.preparation import config_for
from scania_outliers.modeling.optimization.frozen_plan import frozen
from scania_outliers.modeling.optimization.settings import MODELS, AGG, PRIMARY
from scania_outliers.modeling.strategies import DetectorFactory
from scania_outliers.modeling.detector_service import scorer
from scania_outliers.modeling.adapters import last_windows
from scania_outliers.evaluation.inference import score_rows, evaluate_rows, paired_differences
from scania_outliers.evaluation.synthetic_proxy import synthetic_objective
from scania_outliers.evaluation import hypothesis_tests as ht

def test_final(base,root,parts,bootstrap,models=MODELS,selected_seed=None,consolidate=False):
    f=frozen(base,root,parts); all_rows={}; summaries=[]
    if (root/'final_summary.json').exists(): raise RuntimeError('Final evaluation already completed. Do not use test for a new selection.')
    from scania_outliers.modeling.training.final_fit import fit_ready
    for m in MODELS:
        for seed in f['seeds']:
            d=root/'final'/m/str(seed)
            if not fit_ready(d,m): raise RuntimeError(f'Incomplete fit: {m}/{seed}')
            if read(d/'fit.json')['frozen_digest']!=f.get('model_plan_digests',{}).get(m,digest(f)): raise RuntimeError('All final models must be fit under frozen protocol')
    if consolidate:
        missing=[f'{m}/{seed}' for m in MODELS for seed in f['seeds'] if not all((root/'final'/m/str(seed)/name).is_file() for name in ('test_vehicle_scores.json','test_preparation_manifest.json','hypothesis_h1_controls.json'))]
        if missing: raise RuntimeError('Evaluate before consolidate: '+', '.join(missing))
    test_identity=raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'},False))
    identity_path=root/'test_identity.json'
    if identity_path.exists() and read(identity_path)!=test_identity: raise RuntimeError('Test source changed since evaluation started')
    dump(identity_path,test_identity)
    for m in (() if consolidate else models):
        p=f['models'][m]['params']; c=config_for(base,p,False)
        for seed in f['seeds']:
            if selected_seed is not None and seed!=selected_seed: continue
            d=root/'final'/m/str(seed); fit=read(d/'fit.json'); metadata=fit['metadata']
            if all((d/name).exists() for name in ('test_vehicle_scores.json','test_preparation_manifest.json','hypothesis_h1_controls.json')):
                rows=read(d/'test_vehicle_scores.json')
                dump(d/'individual_metrics.json',evaluate_rows(rows,fit['thresholds'][PRIMARY],bootstrap=bootstrap))
                individual_plots(rows,fit,d,m)
                print(f'[CACHED] {m}/{seed}: scores reused; individual metrics and plots verified by regeneration.',flush=True)
                continue
            # Exactly reuse the train-fitted transformations saved with this checkpoint.
            mpath=d/'frozen_preprocessing.json'; dump(mpath,metadata)
            cpath=d/'frozen_test_config.yaml'; cpath.write_text(yaml.safe_dump(c,sort_keys=False))
            key=digest({k:metadata.get(k) for k in ('source_feature_cols','selected_feature_cols','imputation_values','scaling_values','window_size','stride','delta_time_feature','scaling_method','approved_counter_columns','counter_representation','histogram_groups_used')})
            test_dir=root/'test_cache'/key; marker=test_dir/'test_manifest.json'
            if not marker.exists() or not (test_dir/'test'/'_SUCCESS').is_file() or not any((test_dir/'test').glob('*.parquet')) or read(marker)['source_identity']!=raw_source_identity(c):
                marker.unlink(missing_ok=True)
                subprocess.run([sys.executable,str(Path(__file__).resolve().parents[3]/'scripts/prepare_frozen_test.py'),'--config',str(cpath),'--metadata',str(mpath),'--output',str(test_dir)],check=True)
            obj = DetectorFactory.create(m).load(d,p,c,metadata)
            score=scorer(m,obj,c['modeling']['device'])
            rows=score_rows(test_dir/'test',score,config=c); all_rows[(m,seed)]=rows
            # H1 uses unseen reference-negative vehicles and independent perturbation seed.
            ref=labels(base,'test'); neg=[r['vehicle_id'] for r in rows if ref.get(r['vehicle_id'])==0]
            X,ids=last_windows(test_dir/'test',neg,ht.CONTROL_LIMIT); paired={}
            _,control=synthetic_objective(score,X,seed=ht.CONTROL_SEED,metadata=metadata,paired=paired)
            dump(d/'hypothesis_h1_controls.json',{'frozen_digest':digest(f),'source_identity':test_identity,'seed':seed,'control_seed':ht.CONTROL_SEED,'summary':control,'rows':[{'vehicle_id':v,'deltas':{k:values[i] for k,values in paired.items()}} for i,v in enumerate(ids)]})
            dump(d/'test_vehicle_scores.json',rows)
            dump(d/'test_preparation_manifest.json',read(marker))
            dump(d/'individual_metrics.json',evaluate_rows(rows,fit['thresholds'][PRIMARY],bootstrap=bootstrap))
            individual_plots(rows,fit,d,m)
        # Keep only the current model test cache; scores and metadata persist.
        if (root/'test_cache').exists(): shutil.rmtree(root/'test_cache')
    if not consolidate:
        return
    for m in MODELS:
        for seed in f['seeds']:
            d=root/'final'/m/str(seed)
            manifest=read(d/'test_preparation_manifest.json')
            if manifest['source_identity']!=test_identity: raise RuntimeError('Stale test predictions')
            all_rows[(m,seed)]=read(d/'test_vehicle_scores.json')
    ref=labels(base,'test')
    for rows in all_rows.values():
        if any(r['vehicle_id'] not in ref or int(ref[r['vehicle_id']]>0)!=r['y_true'] for r in rows): raise ValueError('Test reference ID/label mismatch')
    common=set.intersection(*[set(r['vehicle_id'] for r in rows) for rows in all_rows.values()])
    for (m,seed),rows in all_rows.items():
        d=root/'final'/m/str(seed); fit=read(d/'fit.json'); thresholds=fit['thresholds']; primary=evaluate_rows(rows,thresholds[PRIMARY],bootstrap=bootstrap); matched=evaluate_rows([r for r in rows if r['vehicle_id'] in common],thresholds[PRIMARY],bootstrap=bootstrap)
        profile=[{'class_label':i,'n':len(s),'mean':float(np.mean(s)) if s else None,'median':float(np.median(s)) if s else None} for i in range(5) for s in [[r[PRIMARY] for r in rows if ref.get(r['vehicle_id'])==i]]]
        dump(d/'metrics.json',{'all':primary,'common':matched,'coverage':len(set(r['vehicle_id'] for r in rows)&set(ref))/len(ref),'coverage_by_class':{str(i):sum(ref.get(r['vehicle_id'])==i for r in rows)/max(1,sum(v==i for v in ref.values())) for i in range(5)},'class_profile':profile,'class_0_vs_1_to_4_auc':{str(i):float(roc_auc_score([int(ref[r['vehicle_id']]==i) for r in rows if ref[r['vehicle_id']] in (0,i)],[r[PRIMARY] for r in rows if ref[r['vehicle_id']] in (0,i)])) if {0,i}.issubset({ref[r['vehicle_id']] for r in rows}) else None for i in range(1,5)},'aggregation_descriptive':{a:evaluate_rows(rows,thresholds[a],a,0) for a in AGG}})
        from scania_outliers.reporting.visualization import save_roc_curve, save_precision_recall_curve, save_confusion_matrix_plot
        matched_rows=[r for r in rows if r['vehicle_id'] in common and r['y_true'] in (0,1)]; yy=[r['y_true'] for r in matched_rows]; ss=[r[PRIMARY] for r in matched_rows]
        save_roc_curve(yy,ss,d/'roc.png',m); save_precision_recall_curve(yy,ss,d/'precision_recall.png',m); save_confusion_matrix_plot(yy,[int(v>thresholds[PRIMARY]) for v in ss],d/'confusion_matrix.png',m)
        summaries.append({'model':m,'seed':seed,**{k:matched[k] for k in ('roc_auc','average_precision','f1_score','precision','recall','accuracy','prevalence','tp','tn','fp','fn')},'coverage':len(rows)/len(ref),'fit_elapsed_seconds':fit.get('history',{}).get('fit_elapsed_seconds')})
    controls={}
    for m,seed in all_rows:
        control=read(root/'final'/m/str(seed)/'hypothesis_h1_controls.json')
        if control['frozen_digest']!=digest(f) or control['source_identity']!=test_identity or control['seed']!=seed or control['control_seed']!=ht.CONTROL_SEED: raise RuntimeError('Stale hypothesis control')
        controls[m,seed]=control['rows']
    hypothesis=ht.contrasts(all_rows,controls,ref,f['seeds'],common,bootstrap)
    dump(root/'hypothesis_tests.json',hypothesis)
    import pandas as pd
    pd.DataFrame(hypothesis['contrasts']).to_csv(root/'hypothesis_tests.csv',index=False)
    pd.DataFrame([{'hypothesis':h,**v} for h,v in hypothesis['decisions'].items()]).to_csv(root/'hypothesis_decisions.csv',index=False)
    comparisons=paired_differences(all_rows,f['seeds'],common,bootstrap)
    dump(root/'paired_bootstrap.json',comparisons)
    import pandas as pd
    pd.DataFrame(summaries).to_csv(root/'final_metrics_by_seed.csv',index=False)
    dump(root/'final_summary.json',{'paired_differences_vs_lstm':comparisons,'common_vehicles':len(common),'hypothesis_decisions':hypothesis['decisions'],'runs':summaries,'seed_summary':{m:{k:{'mean':float(np.mean(v)),'std':float(np.std(v,ddof=1))} for k in ('roc_auc','average_precision','f1_score') for v in [[r[k] for r in summaries if r['model']==m]]} for m in MODELS}})


def individual_plots(rows,fit,d,m):
    from scania_outliers.reporting.visualization import save_roc_curve,save_precision_recall_curve,save_confusion_matrix_plot
    rr=[r for r in rows if r['y_true'] in (0,1)];yy=[r['y_true'] for r in rr];ss=[r[PRIMARY] for r in rr]
    save_roc_curve(yy,ss,d/'individual_roc.png',m);save_precision_recall_curve(yy,ss,d/'individual_pr.png',m);save_confusion_matrix_plot(yy,[int(x>fit['thresholds'][PRIMARY]) for x in ss],d/'individual_confusion.png',m)
