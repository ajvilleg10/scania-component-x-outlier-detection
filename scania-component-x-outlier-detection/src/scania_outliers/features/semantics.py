"""Source-grounded semantic candidates for SCANIA Component X (Kharazian et al. 2025).
The anonymized names do not imply physical quantities; only train-based checks
can admit transformations. No test data is consulted by the plan builder.
"""
from __future__ import annotations

COUNTERS = ('171_0','666_0','427_0','837_0','309_0','835_0','370_0','100_0')
HISTOGRAMS = {k: [f'{k}_{i}' for i in range(n)] for k,n in [('167',10),('272',10),('291',11),('158',10),('459',20),('397',36)]}


def counter_admissible(n_pairs, n_decrease, min_pairs=100, minimum_nondecreasing=.95):
    return n_pairs>=min_pairs and 0<=n_decrease<=n_pairs and 1-n_decrease/max(1,n_pairs)>=minimum_nondecreasing


def profile_semantics(df, vehicle_col, time_col, min_pairs=100, minimum_nondecreasing=.95, minimum_hist_valid=.95):
    from pyspark.sql import functions as F, Window
    from scania_outliers.preprocessing.transformations import _safe_numeric
    present = [c for c in COUNTERS if c in df.columns]
    w = Window.partitionBy(vehicle_col).orderBy(time_col)
    # Only non-missing adjacent observations, no bridging missing values.
    lagged = df.select(*[(_safe_numeric(c)-F.lag(_safe_numeric(c)).over(w)).alias(c) for c in present]) if present else None
    counts = lagged.agg(*[expr for c in present for expr in (F.count(c).alias(c+'__n'),F.sum(F.when(F.col(c)<0,1).otherwise(0)).alias(c+'__down'),F.sum(F.when(F.col(c)>0,1).otherwise(0)).alias(c+'__up'))]).first().asDict() if present else {}
    counters=[]
    for c in COUNTERS:
        n=int(counts.get(c+'__n') or 0); down=int(counts.get(c+'__down') or 0); up=int(counts.get(c+'__up') or 0)
        counters.append({'column':c,'valid_adjacent_pairs':n,'decreasing_pairs':down,'increasing_pairs':up,'nondecreasing_fraction':1-down/n if n else None,'admissible':counter_admissible(n,down,min_pairs,minimum_nondecreasing) and up>0})
    hist=[]; expressions=[]
    for key,cols in HISTOGRAMS.items():
        if not set(cols)<=set(df.columns): continue
        valid=F.lit(True); total=F.lit(0.)
        for c in cols:
            x=_safe_numeric(c); valid=valid & x.isNotNull() & (x>=0); total=total+x
        expressions.append(F.sum(F.when(valid & (total>0),1).otherwise(0)).alias(key))
    counts_h=df.agg(F.count('*').alias('n'),*expressions).first().asDict(); n=int(counts_h['n'])
    for key,cols in HISTOGRAMS.items():
        good=int(counts_h.get(key) or 0); frac=good/n if n else 0.
        hist.append({'group':key,'columns':cols,'complete_positive_sum_rows':good,'valid_fraction':frac,'admissible':set(cols)<=set(df.columns) and good>=min_pairs and frac>=minimum_hist_valid})
    return {'source':'Kharazian et al. (2025), https://doi.org/10.1038/s41597-025-04802-6','rules':{'min_pairs_or_rows':min_pairs,'minimum_nondecreasing':minimum_nondecreasing,'minimum_hist_valid':minimum_hist_valid},'counters':counters,'histograms':hist,'approved_counter_columns':[x['column'] for x in counters if x['admissible']],'approved_histogram_groups':{x['group']:x['columns'] for x in hist if x['admissible']}}


def add_histogram_proportions(df, groups):
    """Preserve original bins; add within-readout relative profiles only for valid rows.
    These ratios describe distributions, not necessarily physical rates or increments.
    Missing, negative or zero-total groups yield missing derived features.
    """
    from pyspark.sql import functions as F
    from scania_outliers.preprocessing.transformations import _safe_numeric
    extra=[]
    for group,cols in sorted(groups.items()):
        if list(cols)!=HISTOGRAMS.get(group) or not set(cols)<=set(df.columns):
            raise ValueError(f'Invalid histogram group: {group}')
        valid=F.lit(True); total=F.lit(0.)
        for c in cols:
            x=_safe_numeric(c); valid=valid & x.isNotNull() & (x>=0); total=total+x
        for c in cols:
            name=c+'__proportion'
            if name in df.columns: raise ValueError('Histogram feature name collision')
            extra.append(F.when(valid & (total>0),_safe_numeric(c)/total).alias(name))
    return df.select('*',*extra) if extra else df
