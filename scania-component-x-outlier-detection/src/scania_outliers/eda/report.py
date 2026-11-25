"""Distributed population statistics and bounded reproducible visual samples."""
from pathlib import Path
from scania_outliers.data.quality import save_rows_csv
from scania_outliers.reporting.visualization import save_missing_values_plot, save_feature_distributions, save_feature_boxplots


def finite(c):
    from pyspark.sql import functions as F
    x=F.col(c).cast('double')
    return F.when(x.isNotNull() & ~F.isnan(x) & (F.abs(x)!=float('inf')),x)


def numeric_stats(df, columns, chunk=12, total_rows=None):
    from pyspark.sql import functions as F
    rows=[]; n=df.count() if total_rows is None else total_rows
    for start in range(0,len(columns),chunk):
        cols=columns[start:start+chunk]; work=df.select(*[finite(c).alias(f'x{i}') for i,c in enumerate(cols)])
        expr=[]
        for i,c in enumerate(work.columns):
            x=F.col(c)
            for name,stat in [('count',F.count(x)),('mean',F.mean(x)),('std',F.stddev(x)),('variance',F.variance(x)),('min',F.min(x)),('max',F.max(x)),('skewness',F.skewness(x)),('kurtosis',F.kurtosis(x)),('zeros',F.sum(F.when(x==0,1).otherwise(0))),('distinct_approx',F.approx_count_distinct(x)),('quantiles',F.percentile_approx(x,[.01,.05,.25,.5,.75,.95,.99],1000))]: expr.append(stat.alias(f'{i}_{name}'))
        result=work.agg(*expr).first().asDict()
        qs=[result.pop(f"{i}_quantiles") or [] for i in range(len(cols))]
        deviations=work.select(*[F.abs(F.col(c)-F.lit(q[3] if q else None)).alias(c) for c,q in zip(work.columns,qs)])
        mad=deviations.approxQuantile(work.columns,[.5],.001)
        for i,c in enumerate(cols):
            r={'column':c,**{k.split('_',1)[1]:v for k,v in result.items() if k.startswith(f'{i}_')}}
            r.update(dict(zip(('p01','p05','q1','median','q3','p95','p99'),qs[i] or [None]*7)))
            r.update(missing_count=n-r['count'],missing_ratio=(n-r['count'])/max(n,1),iqr=qs[i][4]-qs[i][2] if qs[i] else None,mad=mad[i][0] if mad[i] else None)
            rows.append(r)
    return rows


def population_histogram(df, column, bins=40):
    """Exact counts for equal-width bins; at most `bins` rows reach Python."""
    from pyspark.sql import functions as F
    from pyspark.storagelevel import StorageLevel
    if bins < 1:
        raise ValueError('bins must be positive')
    work = df.select(finite(column).alias('_value')).where(F.col('_value').isNotNull()).persist(StorageLevel.DISK_ONLY)
    try:
        stats = work.agg(F.min('_value').alias('lo'), F.max('_value').alias('hi'), F.count('*').alias('n')).first()
        lo, hi, n = stats['lo'], stats['hi'], stats['n']
        if not n:
            return []
        if lo == hi:
            return [{'lower': lo-.5, 'upper': hi+.5, 'count': n}]
        width = (hi-lo)/bins
        bucket = F.greatest(F.lit(0), F.least(F.lit(bins-1), F.floor((F.col('_value')-lo)/width))).cast('int')
        counts = {r['_bin']: r['count'] for r in work.groupBy(bucket.alias('_bin')).count().collect()}
        return [{'lower':lo+i*width,'upper':hi if i==bins-1 else lo+(i+1)*width,'count':counts.get(i,0)} for i in range(bins)]
    finally:
        work.unpersist()


def bounded_sample(df, columns, v, t, limit=5000):
    from pyspark.sql import functions as F
    return df.select(v,t,*[finite(c).alias(c) for c in columns]).orderBy(F.xxhash64(F.col(v),F.col(t),F.lit(42)),v,t).limit(limit).toPandas()


def plot_bar(rows, x, y, path, title):
    import matplotlib.pyplot as plt
    if not rows:return
    fig,ax=plt.subplots(figsize=(8,4)); ax.bar([str(r[x]) for r in rows],[r[y] for r in rows]); ax.set(title=title,xlabel=x,ylabel=y); ax.tick_params(axis='x',rotation=45);fig.tight_layout();fig.savefig(path,dpi=150);plt.close(fig)


def explore(df, label_df, output, vehicle='vehicle_id', time='time_step', label='class_label', sample_limit=5000):
    from pyspark.sql import functions as F, Window
    import matplotlib.pyplot as plt
    output=Path(output); tables=output/'tables'; figures=output/'figures';tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    from scania_outliers.data.quality import DataQualityAnalyzer
    from scania_outliers.preprocessing.transformations import get_numeric_columns
    qa=DataQualityAnalyzer(df); cols=get_numeric_columns(df,exclude=[vehicle,time,'y_true','class_label','in_study_repair']); n=df.count()
    if not cols: raise ValueError('No numerical operational variables')
    stats=numeric_stats(df,cols,total_rows=n); save_rows_csv(stats,tables/'descriptive_statistics.csv'); save_rows_csv(qa.schema_rows(),tables/'schema.csv')
    missing=qa.missing_report();save_rows_csv(missing,tables/'missing.csv');save_missing_values_plot(missing,figures/'missing.png')
    nonfinite=df.agg(*[F.sum(F.when(F.isnan(F.col(c).cast('double')) | (F.abs(F.col(c).cast('double'))==float('inf')),1).otherwise(0)).alias(c) for c in cols]).first().asDict() if cols else {}
    save_rows_csv([{'column':c,'nonfinite':v} for c,v in nonfinite.items()],tables/'nonfinite.csv')
    classes=[r.asDict() for r in label_df.select(vehicle,label).distinct().groupBy(label).count().orderBy(label).collect()];save_rows_csv(classes,tables/'classes.csv');plot_bar(classes,label,'count',figures/'classes.png','Referencias por vehículo')
    lengths=df.groupBy(vehicle).count()
    length_rows=[r.asDict() for r in lengths.withColumnRenamed('count','readouts').groupBy('readouts').count().orderBy('readouts').collect()];save_rows_csv(length_rows,tables/'trajectory_lengths.csv')
    fig,ax=plt.subplots(figsize=(9,4));ax.bar([r['readouts'] for r in length_rows],[r['count'] for r in length_rows]);ax.set(title='Longitud de trayectorias (población)',xlabel='Lecturas por vehículo',ylabel='Vehículos');fig.tight_layout();fig.savefig(figures/'trajectory_lengths.png',dpi=150);plt.close(fig)
    gaps=df.select(vehicle,F.col(time).cast('double').alias(time)).withColumn('gap',F.col(time)-F.lag(time).over(Window.partitionBy(vehicle).orderBy(time))).where(F.col('gap').isNotNull())
    gap_rows=population_histogram(gaps,'gap',bins=40)
    save_rows_csv(gap_rows,tables/'gap_histogram_population.csv',fieldnames=['lower','upper','count'])
    fig,ax=plt.subplots();ax.bar([r['lower'] for r in gap_rows],[r['count'] for r in gap_rows],width=[r['upper']-r['lower'] for r in gap_rows],align='edge');ax.set(title=f'Intervalos temporales (población n={sum(r["count"] for r in gap_rows)})',xlabel='time_step',ylabel='Frecuencia');fig.savefig(figures/'gaps.png',dpi=150);plt.close(fig)
    if cols:
        sample=bounded_sample(df,cols,vehicle,time,sample_limit); values=sample[cols].to_numpy(dtype=float)
        for i in range(0,len(cols),6):
            names=cols[i:i+6];save_feature_distributions(values[:,i:i+6],names,figures/f'histograms_{i//6:02}.png');save_feature_boxplots(values[:,i:i+6],names,figures/f'boxplots_{i//6:02}.png')
        corr=sample[cols].corr();corr.to_csv(tables/'sample_pearson.csv'); sample[cols].corr(method='spearman').to_csv(tables/'sample_spearman.csv')
        fig,ax=plt.subplots(figsize=(12,10)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');fig.colorbar(im,ax=ax);ax.set(title=f'Pearson (muestra n={len(sample)})');fig.savefig(figures/'correlation.png',dpi=150);plt.close(fig)
        # Select complete trajectories, bounded before collecting.
        ids=lengths.where(F.col('count')<=max(1,sample_limit//4)).orderBy(F.xxhash64(vehicle,F.lit(42))).limit(4).select(vehicle)
        trajectories=df.join(ids,vehicle,'inner').select(vehicle,time,*[finite(c).alias(c) for c in cols[:4]]).orderBy(vehicle,time).toPandas()
        for c in cols[:4]:
            fig,ax=plt.subplots();
            for vid,g in trajectories.groupby(vehicle):ax.plot(g[time],g[c],label=str(vid))
            ax.set(title=f'{c}: vehículos completos seleccionados (n={trajectories[vehicle].nunique()})',xlabel=time);
            if not trajectories.empty:ax.legend();
            fig.savefig(figures/f'trajectory_{cols.index(c)}.png',dpi=150);plt.close(fig)
    summary={'rows':n,'vehicles':lengths.count(),'columns':len(df.columns),'exact_duplicate_rows':qa.duplicated_count(),'duplicate_key_rows':qa.duplicated_count([vehicle,time]),'plot_sample_max':sample_limit,'statistics':'population; approximate quantiles, MAD and cardinalities; full gap histogram; bounded feature plots and correlations'}
    save_rows_csv([summary],tables/'dataset_summary.csv')
    return summary


def preprocessing_report(before,after,source,scaled,vehicle,time,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    a=bounded_sample(before,source,vehicle,time,2000);b=bounded_sample(after,scaled,vehicle,time,2000)
    from scania_outliers.data.quality import DataQualityAnalyzer
    before_missing={r['column']:r for r in DataQualityAnalyzer(before.select(*source)).missing_report()}
    after_missing={r['column']:r for r in DataQualityAnalyzer(after.select(*scaled)).missing_report()}
    save_rows_csv([{'feature':c,'before_missing':before_missing[c]['missing_count'],'after_missing':after_missing[d]['missing_count'],'before_ratio':before_missing[c]['missing_ratio'],'after_ratio':after_missing[d]['missing_ratio']} for c,d in zip(source,scaled)],output/'population_missing_before_after.csv')
    rows=[]
    for c,d in zip(source,scaled):
        x=a[c].dropna();y=b[d].dropna();rows.append({'feature':c,'before_missing':int(a[c].isna().sum()),'after_missing':int(b[d].isna().sum()),'before_min':x.min(),'before_max':x.max(),'after_min':y.min(),'after_max':y.max(),'before_median':x.median(),'after_median':y.median()})
    save_rows_csv(rows,output/'sample_before_after.csv')
    for i in range(0,len(source),6):
        save_feature_boxplots(a[source[i:i+6]].to_numpy(float),source[i:i+6],output/f'before_{i//6:02}.png');save_feature_boxplots(b[scaled[i:i+6]].to_numpy(float),source[i:i+6],output/f'after_{i//6:02}.png')
        save_feature_distributions(a[source[i:i+6]].to_numpy(float),source[i:i+6],output/f'before_hist_{i//6:02}.png');save_feature_distributions(b[scaled[i:i+6]].to_numpy(float),source[i:i+6],output/f'after_hist_{i//6:02}.png')
