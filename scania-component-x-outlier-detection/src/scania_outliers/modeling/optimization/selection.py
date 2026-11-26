"""Optuna selection, pruning and multi-seed confirmation on development only."""
import hashlib
import numpy as np
import torch
from scania_outliers.modeling.optimization.settings import WINDOWS, SEEDS
from scania_outliers.infrastructure.identity import dump, read, digest
from scania_outliers.preprocessing.preparation import prepare
from scania_outliers.modeling.adapters import eligible_ids, last_windows
from scania_outliers.modeling.detector_service import suggest, fit_detector, scorer
from scania_outliers.evaluation.synthetic_proxy import synthetic_objective

def run_tune(base,root,models,trials,epochs,parts):
    import optuna
    root.mkdir(parents=True,exist_ok=True)
    # Common latest-window selection cohort; coverage penalty relative to W5.
    if base['execution'].get('mode')=='full' and base.get('optimization',{}).get('require_feature_plan'):
        plan=read(root/'development_diagnostics.json')['window_plan']
        reference_n=plan['reference_w5_negative']; common=plan['selection_negative_ids']
    else:
        _,short,_=prepare(base,{'window_size':5,'stride':5,'clip':'none','delta':True},root)
        reference_n=len(eligible_ids(short/'validation')&set(parts['selection']))
        _,anchor,_=prepare(base,{'window_size':max(base.get('optimization',{}).get('window_sizes',WINDOWS)),'stride':5,'clip':'none','delta':True},root)
        common=sorted(eligible_ids(anchor/'validation')&set(parts['selection']))
    if not reference_n: raise ValueError('No reference vehicles at window_size=5')
    if len(common)<int(base.get('optimization',{}).get('minimum_common_vehicles',16)): raise ValueError(f'Insufficient common selection vehicles: {len(common)}; revise the candidate window range before starting a new study')
    common=sorted(common,key=lambda x:hashlib.sha256(x.encode()).hexdigest())[:512]
    cohort=root/'selection_cohort.json'
    if cohort.exists() and read(cohort)!=common: raise RuntimeError('Selection cohort changed')
    dump(cohort,common)
    dump(root/'coverage_reference.json',{'selection_vehicles_at_w5':reference_n,'common_sample_size':len(common),'coverage_penalty':.10})
    for model in models:
        study=optuna.create_study(study_name=model,storage=f'sqlite:///{root / "optuna.sqlite3"}',load_if_exists=True,direction='maximize',sampler=optuna.samplers.TPESampler(seed=42),pruner=optuna.pruners.HyperbandPruner(min_resource=min(5,epochs),max_resource=epochs,reduction_factor=3))
        def objective(trial):
            p=suggest(trial,model,base)
            if p['stride']>p['window_size']: raise optuna.TrialPruned('Stride exceeds window size')
            c,w,meta=prepare(base,p,root); X,ids=last_windows(w/'validation',common); metadata=read(meta)
            if set(ids)!=set(common): raise ValueError('Selection cohort mismatch')
            coverage=len(eligible_ids(w/'validation')&set(parts['selection']))/reference_n
            penalty=.10*(1-coverage)
            # Prune on the same synthetic ranking objective, on a smaller fixed subset.
            def cb(epoch,loss,obj):
                value,_=synthetic_objective(scorer(model,obj,c['modeling']['device']),X[:128],metadata=metadata)
                trial.report(value-penalty,epoch)
                if trial.should_prune(): raise optuna.TrialPruned()
            obj,hist=fit_detector(model,p,c,w,parts,42,epochs,cb)
            value,detail=synthetic_objective(scorer(model,obj,c['modeling']['device']),X,metadata=metadata)
            trial.set_user_attr('history',hist); trial.set_user_attr('synthetic',detail); trial.set_user_attr('synthetic_auc',value); trial.set_user_attr('relative_coverage',coverage); trial.set_user_attr('preparation_metadata',metadata); return value-penalty
        if not study.trials:
            # Fixed initial design: each size, stride, clipping policy and delta status appears.
            for i,size in enumerate(base.get('optimization',{}).get('window_sizes',WINDOWS)):
                study.enqueue_trial({'window_size':size,'stride':min(size,(1,3,5,10,5,10)[i]),'clip':'none','scaler':'scalar_robust','delta':i%2==0})
        # Single-writer study: an interrupted RUNNING trial cannot resume its optimizer.
        for old in study.get_trials(deepcopy=False,states=(optuna.trial.TrialState.RUNNING,)):
            study.tell(old.number,state=optuna.trial.TrialState.FAIL)
        completed_or_started=sum(t.state.name in ('COMPLETE','PRUNED') for t in study.trials)
        print(f'[OPTUNA] {model}: valid terminal trials={completed_or_started}; failed={sum(t.state.name=="FAIL" for t in study.trials)}; remaining={max(0,trials-completed_or_started)}',flush=True)
        study.optimize(objective,n_trials=max(0,trials-completed_or_started),gc_after_trial=True,callbacks=[lambda *_: torch.cuda.empty_cache() if torch.cuda.is_available() else None],catch=(ValueError,FloatingPointError,torch.cuda.OutOfMemoryError))
        valid=sum(t.state.name in ('COMPLETE','PRUNED') for t in study.trials)
        if valid<trials:
            raise RuntimeError(f'Optuna incomplete: {valid}/{trials} valid terminal trials. Fix trial errors and rerun the same command; failed trials do not consume the budget.')
        dump(root/f'{model}_best.json',{'params':study.best_params,'value':study.best_value,'trial':study.best_trial.number,'completed_trials':sum(t.state.name=='COMPLETE' for t in study.trials),'budget':trials})
        study.trials_dataframe().to_csv(root/f'{model}_trials.csv',index=False)
        from scania_outliers.reporting.study_reports import optimization_report
        optimization_report(study,root/'04_optimization'/model)


def confirm(base,root,parts,models,epochs,selected_seed=None):
    import optuna
    common=read(root/'selection_cohort.json'); ref=read(root/'coverage_reference.json')['selection_vehicles_at_w5']
    for m in models:
        study=optuna.load_study(study_name=m,storage=f'sqlite:///{root / "optuna.sqlite3"}')
        best_record=read(root/f'{m}_best.json')
        if sum(t.state.name in ('COMPLETE','PRUNED') for t in study.trials)<best_record['budget'] or any(t.state.name=='RUNNING' for t in study.trials): raise RuntimeError('Incomplete tuning; rerun tune before confirm')
        completed=sorted((t for t in study.trials if t.state.name=='COMPLETE'),key=lambda t:(-t.value,t.number))
        top=[]; seen=set()
        for t in completed:
            k=digest(t.params)
            if k not in seen: top.append(t); seen.add(k)
            if len(top)==2: break
        if not top: raise RuntimeError('No completed trial: '+m)
        results=[]
        for t in top:
            p=t.params;c,w,meta=prepare(base,p,root); metadata=read(meta);X,ids=last_windows(w/'validation',common)
            if ids!=sorted(common): raise ValueError('Confirmation cohort mismatch')
            coverage=len(eligible_ids(w/'validation')&set(parts['selection']))/ref; runs=[]
            for seed in SEEDS:
                path=root/'confirmation'/m/f'trial_{t.number}_seed_{seed}.json'
                if path.exists():
                    record=read(path)
                    if record['epochs']!=epochs or record['params']!=p: raise RuntimeError('Confirmation budget changed; use new study')
                elif selected_seed is not None and seed!=selected_seed:
                    continue
                else:
                    obj,hist=fit_detector(m,p,c,w,parts,seed,epochs,checkpoint_path=path.with_suffix('.pt'))
                    auc,detail=synthetic_objective(scorer(m,obj,c['modeling']['device']),X,metadata=metadata)
                    record={'trial':t.number,'seed':seed,'params':p,'epochs':epochs,'synthetic_auc':auc,'relative_coverage':coverage,'objective':auc-.10*(1-coverage),'history':hist,'synthetic':detail}
                    dump(path,record)
                    path.with_suffix('.pt').unlink(missing_ok=True)
                runs.append(record)
            if len(runs)!=len(SEEDS): continue
            results.append({'trial':t.number,'params':p,'value':float(np.mean([r['objective'] for r in runs])),'std':float(np.std([r['objective'] for r in runs],ddof=1)),'seeds':list(SEEDS),'epochs':epochs,'runs':runs})
        if len(results)!=len(top):
            print(f'Confirmation partial for {m}; run remaining seeds before freeze')
            continue
        winner=max(results,key=lambda r:(r['value'],-r['std'],-r['trial']))
        dump(root/'confirmation'/m/'summary.json',{'candidates':results,'winner':winner,'study_trial_count':len(study.trials),'complete_trials':len(completed)})
