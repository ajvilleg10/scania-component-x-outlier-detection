"""Public study facade and native command-line interface."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
import time
import csv
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.config import load_config
from scania_outliers.infrastructure.artifact_repository import ArtifactRepository

from scania_outliers.modeling.optimization.settings import MODELS, SEEDS

ROOT = Path(__file__).resolve().parents[3]
BUDGET = {'trials':24, 'tune_epochs':30, 'confirm_epochs':50, 'final_epochs':100, 'bootstrap':1000, 'smoke_epochs':2}

@dataclass(frozen=True)
class StageCommand:
    handler: str
    model_required: bool = False
    seed_allowed: bool = False
    dependencies: tuple[str, ...] = ()

COMMANDS = {
    'ingest': StageCommand('_ingest'),
    'validate': StageCommand('_validate'),
    'eda': StageCommand('_eda'),
    'prepare': StageCommand('_prepare', dependencies=('eda',)),
    'smoke': StageCommand('_experiment', True, True),
    'tune': StageCommand('_experiment', True, dependencies=('eda',)),
    'confirm': StageCommand('_experiment', True, True, ('eda',)),
    'freeze': StageCommand('_experiment', dependencies=('eda',)),
    'migrate': StageCommand('_experiment', dependencies=('eda',)),
    'fit': StageCommand('_experiment', True, True, ('eda',)),
    'evaluate': StageCommand('_experiment', True, True, ('eda',)),
    'consolidate': StageCommand('_experiment', dependencies=('eda',)),
    'report': StageCommand('_report'),
    'status': StageCommand('_status'),
}
STAGES = tuple(COMMANDS)
BUDGET_OPTIONS = {'smoke': ('smoke_epochs',), 'tune': ('trials','tune_epochs'),
                  'confirm': ('confirm_epochs',), 'freeze': ('final_epochs',),
                  'consolidate': ('bootstrap',)}

class ScaniaStudy:
    """Facade. Each call is synchronous; the CLI provides process isolation."""
    def __init__(self, config='config/config.study.yaml', name=None, *, runner=subprocess.run):
        self.config_path = Path(config).resolve()
        self.config = load_config(self.config_path)
        self.name = name or self.config.get('study', {}).get('name', 'scania_final')
        if not self.name or Path(self.name).name != self.name or self.name in ('.','..'):
            raise ValueError('Invalid study name')
        self.root = Path(self.config['paths']['experiments_dir']).resolve() / 'optimized' / self.name
        self.repository = ArtifactRepository(self.root)
        self.resolved = self.root / 'config.resolved.yaml'
        self.runner = runner
        overrides = self.config.get('study', {}).get('budget', {})
        if set(overrides) - set(BUDGET):
            raise ValueError('Unknown YAML budget option')
        self.budget = {**BUDGET, **overrides}

    def _call(self, script, *args):
        return self.runner([sys.executable, str(ROOT/script), *map(str,args)], check=True, cwd=ROOT)

    def _ingest(self, **_):
        files = self.config.get('dataset', {}).get('files', {})
        roots = [Path(self.config['paths'][key]) for key in ('raw_dir','raw_dir_alternative') if self.config['paths'].get(key)]
        if files and all(any((root / filename).is_file() for root in roots) for filename in files.values()):
            print('[CACHED] Raw files already present; no download required.')
            return 'cached'
        self._call('scripts/download_kaggle_to_drive.py', '--config', self.config_path)

    def _validate(self, **_):
        self._call('scripts/check_environment.py', '--config', self.config_path)
        self._call('scripts/check_raw_files.py', '--config', self.config_path, '--allow-alternative')
        self._call('scripts/run_development_diagnostics.py', '--config', self.config_path, '--study', self.name, '--validate-only')

    def _eda_ready(self):
        try:
            from scania_outliers.config import load_config
            diagnostic = self.repository.read('development_diagnostics.json')
            resolved = load_config(self.resolved)
            if resolved['optimization']['feature_plan_source_identity'] != raw_source_identity(self.config):
                return False
            for split in ('train', 'validation'):
                folder = self.root/'02_eda'/split
                for name in ('descriptive_statistics.csv','schema.csv','missing.csv','nonfinite.csv','classes.csv','trajectory_lengths.csv','gap_histogram_population.csv','dataset_summary.csv','sample_pearson.csv','sample_spearman.csv'):
                    if not self._file_ready(folder/'tables'/name): return False
                for name in ('missing.png','classes.png','trajectory_lengths.png','gaps.png','correlation.png','window_coverage.png','histograms_00.png','boxplots_00.png'):
                    if not self._file_ready(folder/'figures'/name): return False
                with (folder/'tables'/'descriptive_statistics.csv').open(newline='') as stream:
                    count = sum(1 for _ in csv.DictReader(stream))
                if not count: return False
                for i in range((count+5)//6):
                    if not all(self._file_ready(folder/'figures'/f'{kind}_{i:02}.png') for kind in ('histograms','boxplots')): return False
            return bool(diagnostic['window_plan'] and diagnostic['feature_semantics'])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    @staticmethod
    def _file_ready(path):
        return path.is_file() and path.stat().st_size > 0

    def _eda(self, **_):
        if self._eda_ready():
            print('[CACHED] EDA: verified existing tables and figures.', file=sys.stderr, flush=True)
            return 'cached'
        if self.repository.exists('study_identity.json') or self.repository.exists('frozen.json'):
            raise RuntimeError('EDA artifacts incomplete in locked study; restore verified artifacts or use a new study. No retrospective changes allowed.')
        self._call('scripts/run_development_diagnostics.py', '--config', self.config_path, '--study', self.name)
        if not self._eda_ready():
            raise RuntimeError('EDA process ended without required artifacts')

    def _prepare(self, **_):
        from scania_outliers.pipelines.technical import technical_parameters
        from scania_outliers.preprocessing.preparation import prepare
        base = load_config(self.resolved)
        params = technical_parameters(base)
        params['window_size'] = min(base['optimization']['window_sizes'])
        params['stride'] = min(params['window_size'], params['stride'])
        return prepare(base, params, self.root, detail=True)

    def _report(self, **_):
        from scania_outliers.reporting.study_reports import final_report
        return final_report(self.root)

    def _status(self, **_):
        states = self._stage_states()
        def succeeded(key): return states.get(key,{}).get('state') in ('complete','cached')
        def exists(name): return self._file_ready(self.root/name)
        return {'stage_states': states, 'validated':succeeded('validate') and exists('01_data_quality/validation.json'), 'eda':self._eda_ready(), 'freeze':exists('frozen.json'), 'consolidate':succeeded('consolidate') and exists('final_summary.json') and exists('08_final_report/report.html'), 'report':exists('08_final_report/report.html'), 'models':{m:{'smoke':(self.root.parent/(self.name+'_smoke')/'technical'/m/'42.json').exists(), 'tune':succeeded(f'tune_{m}') and exists(f'{m}_best.json'), 'confirmed':exists(f'confirmation/{m}/summary.json'), 'frozen':exists(f'frozen_models/{m}.json'), 'fit_seeds':[s for s in SEEDS if succeeded(f'fit_{m}_{s}') and all(exists(f'final/{m}/{s}/{n}') for n in ('fit.json','calibration_scores.json','model.joblib' if m=='isolation_forest' else 'model.pt'))], 'evaluated_seeds':[s for s in SEEDS if succeeded(f'evaluate_{m}_{s}') and all(exists(f'final/{m}/{s}/{n}') for n in ('individual_metrics.json','individual_roc.png','individual_pr.png','individual_confusion.png'))]} for m in MODELS}}

    def _stage_states(self):
        states = {}
        for path in sorted((self.root/'stage_manifests').glob('*.json')):
            try:
                record = self.repository.read('stage_manifests/'+path.name)
                states[path.stem] = {**record, 'state': 'unconfirmed_running' if record['state']=='running' else record['state']}
            except (OSError, ValueError, KeyError):
                states[path.stem] = {'state':'invalid_manifest'}
        return states

    def _experiment(self, stage, model, seed, budget):
        from scania_outliers.modeling.optimization import protocol as p
        if stage == 'smoke':
            import yaml
            smoke = load_config(ROOT/'config/config.smoke.yaml')
            smoke['paths'].update(self.config['paths'])
            for key in ('dataset','spark'): smoke[key] = self.config[key]
            smoke['modeling']['device'] = self.config['modeling']['device']
            config = self.root/'smoke.config.yaml'
            config.write_text(yaml.safe_dump(smoke, sort_keys=False))
            study, phase = self.name+'_smoke', 'technical'
        else:
            config, study, phase = self.resolved, self.name, stage
        request = p.ProtocolRequest(config=str(config), study=study, phase=phase, model=model or 'all', seed=seed,
                                    **{('debug_epochs' if k=='smoke_epochs' else k):v for k,v in budget.items()})
        if phase=='confirm':
            previous=self._stage_states().get(f'tune_{model}',{})
            if previous.get('state') in ('failed','interrupted','unconfirmed_running','invalid_manifest'):
                raise RuntimeError('Tuning not confirmed complete; rerun tune before confirm')
        if phase!='consolidate' or not self.repository.exists('final_summary.json'):
            p.execute(request)
        if phase=='consolidate': self._report()
        if phase=='evaluate':
            d=self.root/'final'/model/str(seed)
            if not all(self._file_ready(d/n) for n in ('individual_metrics.json','individual_roc.png','individual_pr.png','individual_confusion.png')):
                raise RuntimeError('Evaluation incomplete: missing metrics or figures')

    def execute(self, stage, model=None, seed=None, **overrides):
        command = COMMANDS[stage]
        if command.model_required and model not in MODELS: raise ValueError('Select one --model')
        if not command.model_required and model is not None and stage!='freeze': raise ValueError('Global stage does not accept a model')
        if stage in ('confirm','fit','evaluate') and seed is None: raise ValueError('Select one --seed per process')
        if seed is not None and (not command.seed_allowed or seed not in SEEDS): raise ValueError('Invalid seed for stage')
        if set(overrides)-set(BUDGET_OPTIONS.get(stage, ())): raise ValueError('Budget option does not apply to this stage')
        budget = {**self.budget, **overrides}
        if any(not isinstance(v,int) or v<1 for v in budget.values()): raise ValueError('Budget must be positive integers')
        if stage=='status': return self._status()
        if stage=='smoke' and seed is None: seed=42
        marker = 'stage_manifests/'+'_'.join(str(x) for x in (stage,model,seed) if x is not None)+'.json'
        start = time.time()
        arguments = dict(stage=stage, model=model, seed=seed, config=str(self.config_path), study=self.name, **budget)
        try:
            previous = self.repository.read(marker).get('state')
        except (OSError, ValueError):
            previous = None
        if previous in ('running','failed','interrupted'):
            print(f'[RECOVERY] {stage}: previous state={previous}; checking recoverable artifacts.', file=sys.stderr, flush=True)
        print(f'[RUNNING] {stage} model={model} seed={seed} study={self.name}', file=sys.stderr, flush=True)
        self.repository.write(marker, dict(state='running', started=start, arguments=arguments, previous_state=previous))
        try:
            for dependency in command.dependencies: self.execute(dependency)
            result = getattr(self, command.handler)(stage=stage,model=model,seed=seed,budget=budget)
            state = 'cached' if isinstance(result,str) and result=='cached' else 'complete'
            self.repository.write(marker, dict(state=state,started=start,elapsed_seconds=time.time()-start,arguments=arguments,previous_state=previous))
            print(f'[{state.upper()}] {stage} ({time.time()-start:.1f}s) artifacts={self.root}', file=sys.stderr, flush=True)
            return result
        except BaseException as exc:
            self.repository.write(marker, dict(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',started=start,elapsed_seconds=time.time()-start,error=f'{type(exc).__name__}: {exc}',arguments=arguments,previous_state=previous))
            print(f'[FAILED] {stage}: {type(exc).__name__}: {exc}', file=sys.stderr, flush=True)
            raise

    def ingest(self): return self.execute('ingest')
    def validate(self): return self.execute('validate')
    def eda(self): return self.execute('eda')
    def prepare(self): return self.execute('prepare')
    def smoke(self, model, seed=42, **kw): return self.execute('smoke',model,seed,**kw)
    def tune(self, model, **kw): return self.execute('tune',model,**kw)
    def confirm(self, model, seed, **kw): return self.execute('confirm',model,seed,**kw)
    def freeze(self, model=None, **kw): return self.execute('freeze',model,**kw)
    def migrate(self): return self.execute('migrate')
    def fit(self, model, seed, **kw): return self.execute('fit',model,seed,**kw)
    def evaluate(self, model, seed, **kw): return self.execute('evaluate',model,seed,**kw)
    def consolidate(self, **kw): return self.execute('consolidate',**kw)
    def report(self): return self.execute('report')
    def status(self): return self.execute('status')

