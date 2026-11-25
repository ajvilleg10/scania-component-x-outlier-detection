"""Development-only validation of operational schema, references and split keys."""
from scania_outliers.data.silver import development_readouts
from scania_outliers.preprocessing.transformations import get_numeric_columns


def validate_development(loader, cfg):
    from pyspark.sql import functions as F
    if not cfg['execution'].get('development_only'):
        raise ValueError('Development validation cannot inspect test data')
    v=cfg['dataset']['vehicle_col']; t=cfg['dataset']['time_col']; frames={}; summaries={}; feature_sets={}
    for split, alias, label, max_class in [('train','train_tte','in_study_repair',1),('validation','validation_labels','class_label',4)]:
        frame=development_readouts(loader,cfg,split)
        refs=loader.read_csv(alias)
        if not {v,t} <= set(frame.columns) or not {v,label} <= set(refs.columns):
            raise ValueError(f'Missing schema keys in {split}')
        numeric=get_numeric_columns(frame,exclude=[v,t,'y_true','class_label','in_study_repair']);feature_sets[split]=set(numeric)
        if not numeric:raise ValueError(f'No numerical operational columns in {split}')
        x=F.col(label).cast('double')
        if refs.where(F.col(v).isNull() | x.isNull() | F.isnan(x) | (x<0) | (x>max_class) | (x!=F.floor(x))).limit(1).count():
            raise ValueError(f'Invalid reference in {split}')
        refs=refs.select(v,x.cast('int').alias(label)).distinct()
        if refs.groupBy(v).count().where(F.col('count')>1).limit(1).count():raise ValueError(f'Conflicting references in {split}')
        ids=frame.select(v).distinct(); ref_ids=refs.select(v).distinct()
        summaries[split]={'clean_readouts':frame.count(),'vehicles':ids.count(),'reference_vehicles':ref_ids.count(),'unreferenced_readout_vehicles':ids.join(ref_ids,v,'left_anti').count(),'reference_vehicles_without_readouts':ref_ids.join(ids,v,'left_anti').count(),'numeric_features':len(numeric),'class_counts':{str(r[label]):r['count'] for r in refs.groupBy(label).count().collect()}}
        if not summaries[split]['clean_readouts']:raise ValueError(f'Empty {split} split')
        frames[split]=frame
    if frames['train'].select(v).distinct().join(frames['validation'].select(v).distinct(),v,'inner').limit(1).count():raise ValueError('Official train/validation vehicles overlap')
    absent=sorted(feature_sets['train']-feature_sets['validation'])
    if absent:raise ValueError(f'Train numerical variables missing or nonnumeric in validation: {absent}')
    return frames, {'splits':summaries,'extra_validation_numeric_columns':sorted(feature_sets['validation']-feature_sets['train']),'test_inspected':False}
