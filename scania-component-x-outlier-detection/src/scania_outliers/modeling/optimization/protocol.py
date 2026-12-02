"""Experimental coordinator: verifies invariants and delegates to focused services."""
from dataclasses import dataclass
from pathlib import Path
import yaml
from scania_outliers.infrastructure.identity import dump, read, digest, code_identity, environment_record
from scania_outliers.infrastructure.run_state import raw_source_identity, preparation_fingerprint
from scania_outliers.data.partitions import labels, label_file, partition
from scania_outliers.preprocessing.preparation import config_for, prepare
from scania_outliers.modeling.adapters import Stream, loader, compact, eligible_ids, arrow_filter, last_windows
from scania_outliers.modeling.detector_service import suggest, fit_detector, scorer
from scania_outliers.modeling.optimization.settings import MODELS, SEEDS, AGG, PRIMARY, AGG_PRIMARY, WINDOWS, STRIDES
from scania_outliers.modeling.optimization.selection import run_tune, confirm
from scania_outliers.modeling.optimization.frozen_plan import freeze, frozen
from scania_outliers.modeling.training.final_fit import train_final
from scania_outliers.evaluation.final_evaluation import test_final
from scania_outliers.evaluation.synthetic_proxy import synthetic_objective
from scania_outliers.evaluation.inference import score_rows, evaluate_rows, paired_differences
from scania_outliers.evaluation import hypothesis_tests as ht
from scania_outliers.pipelines.technical import technical, technical_parameters

@dataclass(frozen=True)
class ProtocolRequest:
    config: str
    study: str
    phase: str
    model: str = 'all'
    seed: int | None = None
    trials: int = 24
    tune_epochs: int = 30
    confirm_epochs: int = 50
    final_epochs: int = 100
    bootstrap: int = 1000
    debug_epochs: int = 2


def execute(a: ProtocolRequest):
    if a.phase not in ('technical','tune','confirm','freeze','fit','evaluate','consolidate','migrate'):
        raise ValueError('Invalid experimental phase')
    if a.model not in (*MODELS,'all') or (a.seed is not None and a.seed not in SEEDS):
        raise ValueError('Invalid model or seed')
    base=yaml.safe_load(Path(a.config).read_text())
    if not base['execution'].get('development_only',False): raise ValueError('Use the development configuration; test is opened only internally after freeze')
    if base['preprocessing'].get('winsorization',{}).get('enabled') or base['preprocessing'].get('scaling_method')!='scalar_robust': raise ValueError('Primary protocol requires scalar_robust without winsorization')
    if not a.study or Path(a.study).name!=a.study or a.study in ('.','..'): raise ValueError('Study name must be a single path component')
    root=Path(base['paths']['experiments_dir'])/'optimized'/a.study; root.mkdir(parents=True,exist_ok=True)
    if a.trials<1 or a.tune_epochs<1 or a.confirm_epochs<1 or a.final_epochs<1 or a.bootstrap<0: raise ValueError('Invalid experimental budget')
    if base['execution'].get('mode')=='full' and base.get('optimization',{}).get('require_feature_plan',False):
        opt=base['optimization']; diagnostics=read(root/'development_diagnostics.json') if (root/'development_diagnostics.json').exists() else {}; plan=diagnostics.get('feature_semantics')
        if not diagnostics or opt.get('window_plan_digest')!=digest(diagnostics.get('window_plan')) or opt.get('window_sizes')!=diagnostics['window_plan']['admitted_sizes']:
            raise RuntimeError('Window feasibility plan missing or changed')
        if not plan or opt.get('feature_plan_digest')!=digest(plan) or opt.get('feature_plan_source_identity')!=raw_source_identity(base) or base['preprocessing'].get('approved_counter_columns')!=plan['approved_counter_columns'] or base['preprocessing'].get('approved_histogram_groups')!=plan['approved_histogram_groups']:
            raise RuntimeError('Run development diagnostics and use the generated config.resolved.yaml for this study')
    if a.phase=='consolidate' and a.bootstrap!=ht.specification()['bootstrap_replicates']: raise ValueError('Final protocol requires 1000 bootstrap replicates')
    parts=partition(labels(base,'validation')); models=MODELS if a.model=='all' else (a.model,)
    if a.seed is not None and a.phase not in ('fit','evaluate','confirm','technical'): raise ValueError('--seed supported in fit, evaluate, confirm and technical')
    if a.phase in ('migrate','consolidate') and (a.model!='all' or a.seed is not None): raise ValueError('Migrate and consolidate are global phases')
    if a.phase in ('technical','tune','confirm','fit','evaluate') and a.model=='all': raise ValueError('Choose one --model per process for Colab safety')
    if a.phase=='migrate':
        from scania_outliers.infrastructure.migration import migrate
        migrate(base,root,parts)
    elif a.phase=='technical':
        if base['execution'].get('mode')!='debug': raise ValueError('Technical phase requires debug config')
        technical(base,root,models[0],a.debug_epochs,a.seed or 42)
    elif a.phase=='tune':
        if (root/'frozen.json').exists() or (root/'frozen_models'/f'{models[0]}.json').exists(): raise RuntimeError('Model frozen')
        identity={'base':digest(base),'parts':digest(parts),'tune_epochs':a.tune_epochs,'code':code_identity(),'sources':raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'}))}; path=root/'study_identity.json'
        if path.exists() and read(path)!=identity: raise RuntimeError('Study settings changed; run migrate for verified v5.1.0 study or use new study')
        dump(path,identity); dump(root/'environment.json',environment_record()); dump(root/'validation_partitions.json',parts); run_tune(base,root,models,a.trials,a.tune_epochs,parts)
    elif a.phase=='confirm':
        if (root/'frozen.json').exists() or (root/'frozen_models'/f'{models[0]}.json').exists(): raise RuntimeError('Model frozen')
        identity=read(root/'study_identity.json')
        if identity['base']!=digest(base) or identity['parts']!=digest(parts) or identity['code']!=code_identity() or identity['sources']!=raw_source_identity(config_for(base,{'window_size':30,'stride':5,'delta':True,'clip':'none'})): raise RuntimeError('Study identity changed')
        confirm(base,root,parts,models,a.confirm_epochs,a.seed)
    elif a.phase=='freeze': freeze(base,root,parts,a.final_epochs,None if a.model=='all' else a.model)
    elif a.phase=='fit': train_final(base,root,parts,models,a.seed)
    else:
        if base['execution'].get('mode')!='full': raise RuntimeError('Final evaluation is restricted to full mode')
        test_final(base,root,parts,a.bootstrap,models,a.seed,a.phase=='consolidate')
    return 0
