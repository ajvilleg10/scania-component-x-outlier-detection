import numpy as np
import pytest
from scania_outliers.infrastructure.parquet_io import parquet_ready, local_window_mirror
from scania_outliers.preprocessing.transformations import bounded_approx_quantiles


def test_cache_rejects_partial_files(tmp_path):
    (tmp_path/'_SUCCESS').touch()
    assert not parquet_ready(tmp_path)
    (tmp_path/'part-1.parquet').write_bytes(b'example')
    assert parquet_ready(tmp_path)
    (tmp_path/'part-2.parquet').touch()
    assert not parquet_ready(tmp_path)
    assert local_window_mirror(tmp_path) == tmp_path


def test_quantile_chunking_preserves_order():
    class Frame:
        def select(self, *cols): return self
        def approxQuantile(self, cols, probs, error):
            assert len(cols) <= 32 and error == .001
            return [[int(c)] for c in cols]
    assert bounded_approx_quantiles(Frame(), [str(i) for i in range(81)], [.5], .001) == [[i] for i in range(81)]


def test_arrow_rectangular_sliced_batches():
    pa = pytest.importorskip('pyarrow')
    from scania_outliers.modeling.adapters import arrow_windows
    x = np.arange(60, dtype=np.float32).reshape(5,4,3)
    a = pa.array(x.tolist(), type=pa.list_(pa.list_(pa.float32())))
    assert np.array_equal(arrow_windows(a.slice(1,3)), x[1:4])
    assert arrow_windows(a).flags.writeable
    with pytest.raises(ValueError): arrow_windows(pa.array([[[1.]], [[2.,3.]]]))


def test_bounded_spark_write_equivalence(tmp_path):
    pytest.importorskip('pyspark')
    from pyspark.sql import SparkSession
    from scania_outliers.features.windowing import SparkWindowBuilder
    spark = (SparkSession.builder.master('local[2]').appName('bounded-write-test')
             .config('spark.driver.memory','1g').config('spark.sql.shuffle.partitions','4').getOrCreate())
    try:
        rows = [(v,i,float(i),float(i*2),int(v=='b')) for v,n in [('a',13),('b',10),('c',3)] for i in range(n)]
        frame = spark.createDataFrame(rows,['vehicle_id','time_step','a','b','y_true'])
        builder = SparkWindowBuilder(window_size=5,stride=3)
        expected = sorted([r.asDict() for r in builder.build(frame,['a','b'],label_col='y_true').collect()],key=lambda x:x['window_id'])
        meta = builder.write_parquet(builder.build(frame,['a','b'],label_col='y_true',partitions=4),tmp_path/'windows',4)
        actual = sorted([r.asDict() for r in spark.read.parquet(str(tmp_path/'windows')).collect()],key=lambda x:x['window_id'])
        assert actual == expected
        assert meta.n_windows == len(expected) and meta.n_vehicles == 2 and meta.n_features == 2
        assert parquet_ready(tmp_path/'windows')
    finally: spark.stop()
