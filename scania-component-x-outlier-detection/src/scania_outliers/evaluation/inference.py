"""Batched inference, Spark aggregation and per-vehicle metrics."""
import copy, json, subprocess, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from scania_outliers.modeling.datasets import _get_pyarrow_dataset
from scania_outliers.modeling.adapters import arrow_filter
from scania_outliers.evaluation.vehicle_level import aggregate_vehicle_scores
from scania_outliers.evaluation.metrics import binary_classification_metrics
from scania_outliers.infrastructure.identity import dump
from scania_outliers.modeling.optimization.settings import MODELS, PRIMARY

def score_rows(path, score, ids=None, config=None):
    """Score on GPU in batches; aggregate large outputs in a separate Spark job.

    Small inputs retain the exact NumPy implementation, avoiding JVM startup.
    Large inputs persist *scalar scores only* in local temporary Parquet, never
    all operational windows in the Python heap. The aggregate remains one row
    per vehicle for calibration, bootstrap and scikit-learn metrics.
    """
    import tempfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    ids = None if ids is None else set(ids)
    data = _get_pyarrow_dataset(path)
    predicate = arrow_filter(data, ids) if ids is not None else None
    cfg = config or {}
    options = cfg.get('performance', {})
    limit = int(options.get('spark_score_threshold_windows', 100000))
    if limit < 0:
        raise ValueError('spark_score_threshold_windows must be nonnegative')
    use_spark = data.count_rows(filter=predicate) > limit

    def batches():
        for b in data.to_batches(columns=['vehicle_id','start_idx','y_true','X'], filter=predicate, batch_size=128):
            if not len(b):
                continue
            x = np.asarray(b.column('X').to_pylist(), dtype=np.float32)
            scores = np.asarray(score(x), dtype=np.float64)
            if scores.shape != (len(b),) or not np.isfinite(scores).all():
                raise ValueError('Invalid or nonfinite scores')
            yield [{'vehicle_id':str(v), 'y_true':int(y) if y is not None else -1,
                    'outlier_score':float(s), 'start_idx':int(i)}
                   for v,y,s,i in zip(b.column('vehicle_id').to_pylist(), b.column('y_true').to_pylist(), scores, b.column('start_idx').to_pylist())]

    if not use_spark:
        return aggregate_vehicle_scores(row for batch in batches() for row in batch)
    schema = pa.schema([('vehicle_id', pa.string()), ('y_true', pa.int32()),
                        ('outlier_score', pa.float64()), ('start_idx', pa.int64())])
    with tempfile.TemporaryDirectory(prefix='scania_scores_', dir=options.get('local_scratch_dir') or None) as tmp:
        tmp = Path(tmp); parquet = tmp/'scores.parquet'
        # Buffer compact scalar rows only, so the output does not contain
        # thousands of tiny row groups (the GPU batches are deliberately small).
        with pq.ParquetWriter(parquet, schema, compression='snappy') as writer:
            pending = []
            for batch in batches():
                pending.extend(batch)
                if len(pending) >= 16384:
                    writer.write_table(pa.Table.from_pylist(pending, schema=schema)); pending.clear()
            if pending:
                writer.write_table(pa.Table.from_pylist(pending, schema=schema))
        spark_config = copy.deepcopy(cfg.get('spark', {}))
        spark_config.update(master=options.get('score_spark_master','local[2]'),
                            driver_memory=options.get('score_spark_driver_memory','2g'),
                            shuffle_partitions=int(options.get('score_spark_shuffle_partitions',4)))
        dump(tmp/'config.json', {'spark':spark_config})
        output = tmp/'vehicles.jsonl'
        subprocess.run([sys.executable, str(Path(__file__).resolve().parents[3]/'scripts/aggregate_window_scores.py'),
                        '--scores',str(parquet),'--config',str(tmp/'config.json'),'--output',str(output)], check=True)
        with output.open(encoding='utf-8') as f:
            return [json.loads(line) for line in f]


def evaluate_rows(rows,threshold,agg=PRIMARY,bootstrap=1000):
    rr=[r for r in rows if r['y_true'] in (0,1)]; y=np.array([r['y_true'] for r in rr]); s=np.array([r[agg] for r in rr]); pred=(s>threshold).astype(int)
    if len(np.unique(y))!=2: raise ValueError('Evaluation requires both reference classes')
    result=binary_classification_metrics(y,pred,s); result['accuracy']=float(np.mean(y==pred)); result['prevalence']=float(y.mean()); result['threshold']=threshold
    rng=np.random.default_rng(902); groups=[np.flatnonzero(y==v) for v in (0,1)]; vals=[]
    for _ in range(bootstrap):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]); vals.append([roc_auc_score(y[ix],s[ix]),average_precision_score(y[ix],s[ix]),binary_classification_metrics(y[ix],pred[ix])['f1_score']])
    result['ci95_stratified_vehicle_bootstrap']={k:np.quantile(np.array(vals)[:,i],[.025,.975]).tolist() for i,k in enumerate(('roc_auc','average_precision','f1_score'))} if vals else {}
    return result


def paired_differences(all_rows,seeds,common,bootstrap):
    """Paired, stratified vehicle bootstrap of mean seed differences versus LSTM."""
    ids=sorted(common); maps={k:{r['vehicle_id']:r for r in rr} for k,rr in all_rows.items()}
    ids=[v for v in ids if maps[('lstm_autoencoder',seeds[0])][v]['y_true'] in (0,1)]
    y=np.asarray([maps[('lstm_autoencoder',seeds[0])][v]['y_true'] for v in ids]); groups=[np.flatnonzero(y==i) for i in (0,1)]
    if not all(len(g) for g in groups): raise ValueError('Common cohort has only one class')
    scores={k:np.asarray([mp[v][PRIMARY] for v in ids]) for k,mp in maps.items()}
    for mp in maps.values():
        if any(mp[v]['y_true']!=int(yy) for v,yy in zip(ids,y)): raise ValueError('Reference mismatch across detectors')
    rng=np.random.default_rng(2026); samples=[np.arange(len(y))]+[np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]) for _ in range(bootstrap)]
    result={}
    for m in MODELS[1:]:
        result[m]={}
        for name,fn in [('roc_auc',roc_auc_score),('average_precision',average_precision_score)]:
            diffs=[float(np.mean([fn(y[ix],scores[m,seed][ix])-fn(y[ix],scores['lstm_autoencoder',seed][ix]) for seed in seeds])) for ix in samples]
            result[m][name]={'difference_vs_lstm':diffs[0],'ci95':np.quantile(diffs[1:],[.025,.975]).tolist() if bootstrap else None}
    return result
