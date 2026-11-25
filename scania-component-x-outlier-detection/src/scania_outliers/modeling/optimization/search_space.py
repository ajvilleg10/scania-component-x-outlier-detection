"""Shared development-only hyperparameter space."""
WINDOWS=(5,10,20,30,40,50)
STRIDES=(1,3,5,10)

def suggest_parameters(trial, strategy, base=None):
    p={k:trial.suggest_categorical(k,v) for k,v in {'window_size':list((base or {}).get('optimization',{}).get('window_sizes',WINDOWS)),'stride':list(STRIDES),'clip':['none'],'scaler':['scalar_robust'],'delta':[True,False]}.items()}
    # Optional semantic variants must be approved before opening the study.
    approved=(base or {}).get('preprocessing',{}).get('approved_counter_columns',[])
    p['representation']=trial.suggest_categorical('representation',['levels','levels_increments','levels_rates'] if approved else ['levels'])
    p['histogram_proportions']=trial.suggest_categorical('histogram_proportions',[False,True] if (base or {}).get('preprocessing',{}).get('approved_histogram_groups') else [False])
    p.update(strategy.suggest(trial))
    return p
