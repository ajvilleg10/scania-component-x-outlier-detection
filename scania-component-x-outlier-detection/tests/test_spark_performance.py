"""Numerical equivalence and distributed reports, using synthetic data only."""
import numpy as np
import pytest
from scania_outliers.evaluation.vehicle_level import aggregate_vehicle_scores, make_window_predictions


def test_window_predictions_accept_iterables():
    rows = make_window_predictions(iter(['a', 'b']), iter([1., 2.]))
    assert [r['vehicle_id'] for r in rows] == ['a', 'b']
    assert [r['outlier_score'] for r in rows] == [1., 2.]


def test_distributed_coverage_histogram_and_exact_scores():
    pytest.importorskip('pyspark')
    from pyspark.sql import SparkSession
    from scania_outliers.evaluation.spark_scores import aggregate_scores_spark
    from scania_outliers.eda.temporal_analysis import window_coverage_grid
    from scania_outliers.eda.report import population_histogram, numeric_stats
    from scania_outliers.data.quality import DataQualityAnalyzer
    spark = (SparkSession.builder.master('local[2]').appName('scania-performance-test')
             .config('spark.ui.enabled','false').config('spark.sql.shuffle.partitions','2')
             .config('spark.sql.ansi.enabled','true').getOrCreate())
    try:
        rows = [{'vehicle_id':v,'start_idx':i,'outlier_score':s,'y_true':y}
                for v,i,s,y in [('a',8,9.,1),('a',0,1.,1),('a',4,2.,1),('a',6,3.,1),('b',0,0.,0),('c',1,4.,-1),('c',0,4.,-1)]]
        actual = {r['vehicle_id']: r.asDict() for r in aggregate_scores_spark(spark.createDataFrame(rows)).collect()}
        expected = {r['vehicle_id']: r for r in aggregate_vehicle_scores(rows)}
        assert actual.keys() == expected.keys()
        for v,r in expected.items():
            for k,value in r.items():
                assert actual[v][k] == (pytest.approx(value,abs=1e-9) if isinstance(value,float) else value), (v,k)
        df = spark.createDataFrame([(v, i, float(i)) for v,n in [('a',13),('b',6),('c',3)] for i in range(n)], ['vehicle_id','time_step','x'])
        coverage = window_coverage_grid(df,[5,10],[1,5,10])
        for r in coverage:
            size, stride = r['window_size'],r['stride']
            lengths = [n for n in [13,6,3] if n>=size]
            assert r['eligible_vehicles']==len(lengths)
            assert r['estimated_windows']==sum(int(np.ceil((n-size)/stride))+1 for n in lengths)
        hist=population_histogram(df,'x',4)
        assert len(hist)==4 and sum(r['count'] for r in hist)==22
        assert population_histogram(df.where('x=0'),'x')[0]['count']==3
        assert population_histogram(df.where('x<0'),'x')==[]
        assert numeric_stats(df,['x'])[0]['count']==22
        assert all(r['missing_count']==0 for r in DataQualityAnalyzer(df).missing_report())
    finally:
        spark.stop()


def test_arrow_to_spark_aggregation(tmp_path):
    pytest.importorskip('pyspark'); pa=pytest.importorskip('pyarrow')
    import pyarrow.parquet as pq
    from scania_outliers.modeling.optimization.protocol import score_rows
    rows=[{'vehicle_id':v,'start_idx':i,'y_true':int(v=='a'),'X':[[float(i)],[float(i+1)]]}
          for v in ['a','b','c'] for i in range(4)]
    path=tmp_path/'windows';path.mkdir();pq.write_table(pa.Table.from_pylist(rows),path/'data.parquet')
    score=lambda x: np.mean(x*x,axis=(1,2))
    small=score_rows(path,score,{'a','c'},config={'performance':{'spark_score_threshold_windows':1000}})
    large=score_rows(path,score,{'a','c'},config={'performance':{'spark_score_threshold_windows':0,'score_spark_driver_memory':'1g','local_scratch_dir':str(tmp_path)}})
    assert {r['vehicle_id'] for r in large}=={'a','c'}
    small={r['vehicle_id']:r for r in small}
    for r in large:
        for k,value in small[r['vehicle_id']].items():
            assert r[k]==(pytest.approx(value,abs=1e-9) if isinstance(value,float) else value)
    assert not list(tmp_path.glob('scania_scores_*'))
