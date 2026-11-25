"""EDA before selection, restricted to the official development splits."""
import argparse, sys, copy, yaml
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from scania_outliers.config import load_config
from scania_outliers.data.ingestion import ScaniaDataLoader
from scania_outliers.infrastructure.spark_session import create_spark_session
from scania_outliers.data.labels import filter_normal_training_vehicles, attach_vehicle_labels
from scania_outliers.eda.temporal_analysis import window_coverage_grid, time_step_gap_report, trajectory_length_report
from scania_outliers.data.quality import DataQualityAnalyzer
from scania_outliers.infrastructure.identity import dump, digest
from scania_outliers.data.partitions import partition, labels
from scania_outliers.modeling.optimization.settings import WINDOWS
from scania_outliers.features.semantics import profile_semantics
from scania_outliers.infrastructure.run_state import raw_source_identity
from scania_outliers.eda.report import explore, plot_bar

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',default='config/config.study.yaml');ap.add_argument('--study',required=True);ap.add_argument('--validate-only',action='store_true');a=ap.parse_args()
    if Path(a.study).name!=a.study or a.study in ('.','..'): raise ValueError('Invalid study name')
    cfg=load_config(a.config); output=Path(cfg['paths']['experiments_dir'])/'optimized'/a.study/'development_diagnostics.json'
    if not cfg['execution'].get('development_only'):raise ValueError('Development-only EDA required')
    if not a.validate_only and ((output.parent/'study_identity.json').exists() or (output.parent/'frozen.json').exists()):raise RuntimeError('Study already locked')
    spark=create_spark_session(cfg)
    try:
        loader=ScaniaDataLoader.from_config(spark,cfg); v=cfg['dataset']['vehicle_col'];t=cfg['dataset']['time_col']; result={}
        from scania_outliers.data.validation import validate_development
        frames, quality=validate_development(loader,cfg)
        dump(output.parent/'01_data_quality'/'validation.json',{'source_identity':raw_source_identity(cfg),**quality})
        if a.validate_only:return
        train,validation=frames['train'],frames['validation']
        raw_train=loader.read_csv('train_operational'); raw_validation=loader.read_csv('validation_operational')
        for name,frame,label_alias,label_col in [('train',raw_train,'train_tte','in_study_repair'),('validation',raw_validation,'validation_labels','class_label')]:
            from pyspark.storagelevel import StorageLevel
            frame=frame.persist(StorageLevel.DISK_ONLY)
            try:result.setdefault('eda',{})[name]=explore(frame,loader.read_csv(label_alias),output.parent/'02_eda'/name,v,t,label_col)
            finally:frame.unpersist()
        ref=labels(cfg,'validation'); parts=partition(ref)
        # Small, vehicle-level counts only; do not materialize operational features in Python.
        lengths={str(r[v]):int(r['count']) for r in validation.groupBy(v).count().collect()}
        plan_windows=[]
        for size in WINDOWS:
            eligible={k for k,n in lengths.items() if n>=size}
            cal=set(parts['calibration']) & eligible
            plan_windows.append({'window_size':size,'selection_negative':len(eligible & set(parts['selection'])),'selection_positive':sum(ref[x]>0 for x in eligible & set(parts['selection_all'])),'early_negative':len(eligible & set(parts['early'])),'calibration_negative':sum(ref[x]==0 for x in cal),'calibration_positive':sum(ref[x]>0 for x in cal)})
        # Preregistered feasibility rules, not model-performance selection.
        admitted=[x['window_size'] for x in plan_windows if x['selection_negative']>=128 and x['early_negative']>=64 and x['calibration_negative']>=30 and x['calibration_positive']>=5]
        result['window_plan']={'candidates':plan_windows,'admitted_sizes':admitted,'rules':{'selection_negative':128,'early_negative':64,'calibration_negative':30,'calibration_positive':5}}
        if admitted:
            anchor=max(admitted); eligible={k for k,n in lengths.items() if n>=anchor}
            result['window_plan'].update(selection_negative_ids=sorted(eligible&set(parts['selection'])),selection_all_ids=sorted(eligible&set(parts['selection_all'])),reference_w5_negative=sum(lengths.get(k,0)>=5 for k in parts['selection']))
        for split,df in [('train_reference',filter_normal_training_vehicles(train,loader.read_csv('train_tte'),v)),('validation',attach_vehicle_labels(validation,loader.read_csv('validation_labels'),v))]:
            df=df.cache()
            try:
                if split=='train_reference':
                    result['feature_semantics']=profile_semantics(df,v,t)
                result[split]={'trajectory_lengths':trajectory_length_report(df,v),'temporal_gaps':time_step_gap_report(df,v,t),'missing':DataQualityAnalyzer(df).missing_report(),'coverage':window_coverage_grid(df,(5,10,20,30,40,50),(1,3,5,10),v)}
            finally: df.unpersist()
        for split in ('train_reference','validation'):
            coverage=[r for r in result[split]['coverage'] if r['stride']==5]
            plot_bar(coverage,'window_size','coverage_ratio',output.parent/'02_eda'/('train' if split=='train_reference' else 'validation')/'figures'/'window_coverage.png','Cobertura por ventana (stride 5)')
        from scania_outliers.data.quality import save_rows_csv
        semantic_dir=output.parent/'02_eda'/'semantics';semantic_dir.mkdir(parents=True,exist_ok=True)
        semantic=result['feature_semantics']
        save_rows_csv(semantic['counters'],semantic_dir/'counters.csv');save_rows_csv(semantic['histograms'],semantic_dir/'histograms.csv')
        plot_bar(semantic['counters'],'column','decreasing_pairs',semantic_dir/'counter_decreases.png','Pares decrecientes: posibles reinicios')
        plot_bar(semantic['histograms'],'group','valid_fraction',semantic_dir/'histogram_validity.png','Histogramas: fracción válida')
        quality=output.parent/'01_data_quality';quality.mkdir(parents=True,exist_ok=True)
        dump(quality/'development_quality.json',result['eda'])
        # This resolved configuration is the input for all full experimental phases.
        # No performance-based/manual selection of columns is required.
        plan=result['feature_semantics']; resolved=copy.deepcopy(cfg)
        resolved['preprocessing']['approved_counter_columns']=plan['approved_counter_columns']
        resolved['preprocessing']['approved_histogram_groups']=plan['approved_histogram_groups']
        resolved['optimization']['feature_plan_digest']=digest(plan)
        resolved['optimization']['feature_plan_source_identity']=raw_source_identity(cfg)
        if cfg['execution'].get('mode')=='full':
            if not admitted: raise ValueError('No candidate windows satisfy development feasibility rules; inspect dataset before starting study')
            resolved['optimization']['window_sizes']=admitted
            resolved['optimization']['window_plan_digest']=digest(result['window_plan'])
        if cfg['execution'].get('mode')=='full':
            if (output.parent/'study_identity.json').exists() or (output.parent/'frozen.json').exists():
                raise RuntimeError('Diagnostics/configuration already locked; use a new study to change the feature plan')
            output.parent.mkdir(parents=True,exist_ok=True)
            (output.parent/'config.resolved.yaml').write_text(yaml.safe_dump(resolved,sort_keys=False,allow_unicode=True))
        dump(output,result);print(output)
    finally: spark.stop()
if __name__=='__main__': main()
