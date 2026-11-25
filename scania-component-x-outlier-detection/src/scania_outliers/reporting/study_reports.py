"""Reports derived from persisted artifacts; never change model selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve


def save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);fig.tight_layout();fig.savefig(path,dpi=160);plt.close(fig)


def optimization_report(study, output):
    import optuna
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    trials=study.trials_dataframe();trials.to_csv(output/'trials.csv',index=False)
    trials.state.value_counts().rename_axis('state').to_csv(output/'trial_states.csv')
    for name,fn in [('history',optuna.visualization.matplotlib.plot_optimization_history),('importance',optuna.visualization.matplotlib.plot_param_importances),('parallel_coordinates',optuna.visualization.matplotlib.plot_parallel_coordinate),('slice',optuna.visualization.matplotlib.plot_slice)]:
        try:
            if name=='importance' and sum(t.state.name=='COMPLETE' for t in study.trials)<10: continue
            ax=fn(study); first=np.asarray(ax,dtype=object).ravel()[0];save(first.figure,output/f'{name}.png')
        except (ValueError,RuntimeError,IndexError,TypeError,ZeroDivisionError) as e:
            (output/f'{name}_unavailable.txt').write_text(str(e));plt.close('all')


def final_report(root):
    root=Path(root);out=root/'08_final_report';figures=out/'figures';figures.mkdir(parents=True,exist_ok=True)
    metrics=pd.read_csv(root/'final_metrics_by_seed.csv'); summary=metrics.groupby('model')[['average_precision','roc_auc','f1_score','precision','recall','coverage']].agg(['mean','std']);summary.to_csv(out/'comparative_metrics.csv')
    for c in ['average_precision','roc_auc','f1_score','precision','recall','coverage']:
        fig,ax=plt.subplots(figsize=(9,4));s=metrics.groupby('model')[c].agg(['mean','std']);ax.bar(s.index,s['mean'],yerr=s['std'].fillna(0),capsize=4);ax.set(title=f'{c}: media ± DE entre semillas',ylim=(0,1.05));ax.tick_params(axis='x',rotation=20);save(fig,figures/f'{c}.png')
    read=lambda p:json.loads(p.read_text()); records={}
    for m,seed in metrics[['model','seed']].itertuples(index=False,name=None):
        d=root/'final'/m/str(seed); rows=read(d/'test_vehicle_scores.json');records[m,seed]={str(r['vehicle_id']):r for r in rows if r['y_true'] in (0,1)}
    common=sorted(set.intersection(*(set(r) for r in records.values())))
    for seed in sorted(metrics.seed.unique()):
        for kind in ['roc','pr']:
            fig,ax=plt.subplots(figsize=(7,5)); prevalence=None
            for m in sorted(metrics.model.unique()):
                rows=records[m,seed];y=[rows[v]['y_true'] for v in common];s=[rows[v]['last_window_score'] for v in common];prevalence=np.mean(y)
                if kind=='roc':x,z,_=roc_curve(y,s)
                else:z,x,_=precision_recall_curve(y,s)
                ax.plot(x,z,label=m)
            if kind=='roc':ax.plot([0,1],[0,1],'--',label='Azar')
            else:ax.axhline(prevalence,linestyle='--',label='Prevalencia')
            ax.set(title=f'{kind.upper()} · cohorte común · semilla {seed}',xlabel='FPR' if kind=='roc' else 'Recall',ylabel='TPR' if kind=='roc' else 'Precision');ax.legend(fontsize=8);save(fig,figures/f'{kind}_{seed}.png')
    if 'fit_elapsed_seconds' in metrics:
        fig,ax=plt.subplots(figsize=(9,4));s=metrics.groupby('model').fit_elapsed_seconds.mean();ax.bar(s.index,s);ax.tick_params(axis='x',rotation=20);ax.set(title='Tiempo de ajuste registrado por modelo',ylabel='Segundos (media por semilla)');save(fig,figures/'fit_runtime.png')
    hypotheses=pd.read_csv(root/'hypothesis_tests.csv');decisions=pd.read_csv(root/'hypothesis_decisions.csv')
    hjson=read(root/'hypothesis_tests.json')
    for h in ('H1','H2','H3'):
        rows=[r for r in hjson['contrasts'] if r['hypothesis']==h and r['ci95'] is not None];fig,ax=plt.subplots(figsize=(8,4))
        for i,r in enumerate(rows):
            lo,hi=r['ci95'];ax.plot([lo,hi],[i,i],'-');ax.scatter(r['estimate'],i)
        ax.axvline(0,linestyle='--');ax.set(yticks=range(len(rows)),yticklabels=[r['model'] for r in rows],title=f'{h}: efecto e IC95% no ajustado');save(fig,figures/f'{h}_effects.png')
    for m in sorted(metrics.model.unique()):
        for seed in sorted(metrics.seed.unique()):
            d=root/'final'/m/str(seed); fit=read(d/'fit.json'); rows=records[m,seed]; y=[rows[v]['y_true'] for v in common];scores=[rows[v]['last_window_score'] for v in common];threshold=fit['thresholds']['last_window_score']
            from scania_outliers.reporting.visualization import save_confusion_matrix_plot,save_score_distribution
            save_confusion_matrix_plot(y,[int(x>threshold) for x in scores],figures/f'confusion_{m}_{seed}.png',m)
            save_score_distribution(y,scores,figures/f'scores_{m}_{seed}.png',m)
            if (d/'metrics.json').exists():
                details=read(d/'metrics.json');profile=pd.DataFrame(details['class_profile']);fig,ax=plt.subplots();ax.plot(profile.class_label,profile['median'],marker='o');ax.set(title=f'{m} / {seed} · score mediano por clase',xlabel='class_label',ylabel='Score nativo',xticks=range(5));save(fig,figures/f'class_profile_{m}_{seed}.png')
                cov=details['coverage_by_class'];fig,ax=plt.subplots();ax.bar(list(cov),list(cov.values()));ax.set(title=f'{m} / {seed} · cobertura por clase',xlabel='class_label',ylabel='Cobertura',ylim=(0,1.05));save(fig,figures/f'class_coverage_{m}_{seed}.png')
    
    import html
    images=''.join(f'<figure><img width="680" src="figures/{html.escape(p.name)}"><figcaption>{html.escape(p.stem)}</figcaption></figure>' for p in sorted(figures.glob('*.png')))
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>SCANIA | Resultados</title><style>body{font:16px Arial;max-width:1100px;margin:40px auto}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ddd}figure{margin:20px 0}</style><h1>Resultados experimentales SCANIA</h1><p>Cohorte común; desviación entre semillas no es un intervalo de confianza.</p>'+summary.to_html()+decisions.to_html(index=False)+hypotheses.to_html(index=False)+images,encoding='utf-8')
    return out
