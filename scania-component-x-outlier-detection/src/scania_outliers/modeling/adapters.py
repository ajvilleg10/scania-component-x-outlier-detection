"""Arrow-to-Torch and sequence-to-tabular adapters."""
import hashlib
import numpy as np
import torch
from scania_outliers.modeling.datasets import _get_pyarrow_dataset

class Stream(torch.utils.data.IterableDataset):
    def __init__(self,path,batch,ids=None,seed=42,shuffle=False):
        import pyarrow.dataset as ds
        self.path=path; self.batch=batch; self.seed=seed; self.shuffle=shuffle; self.epoch=0
        data=_get_pyarrow_dataset(path); typ=data.schema.field('vehicle_id').type
        import pyarrow as pa
        self.filter=None if ids is None else ds.field('vehicle_id').isin(pa.array(sorted(ids),type=pa.string()).cast(typ))
        self.n=data.count_rows(filter=self.filter)
        if not self.n: raise ValueError('Empty partition after windowing')
    def __len__(self): return self.n
    def __iter__(self):
        rng=np.random.default_rng(self.seed+self.epoch); self.epoch+=1
        data=_get_pyarrow_dataset(self.path); fragments=sorted(data.get_fragments(filter=self.filter),key=lambda f:f.path)
        if self.shuffle: rng.shuffle(fragments)
        for fragment in fragments:
            for b in fragment.to_batches(columns=['X'],filter=self.filter,batch_size=self.batch):
                x=np.asarray(b.column('X').to_pylist(),dtype=np.float32)
                if not len(x): continue
                if self.shuffle: rng.shuffle(x)
                if not np.isfinite(x).all(): raise ValueError('Nonfinite window')
                t=torch.from_numpy(x); yield t,t

def loader(path,batch,ids=None,seed=42,shuffle=False):
    return torch.utils.data.DataLoader(Stream(path,batch,ids,seed,shuffle),batch_size=None)

def compact(x):
    return np.concatenate([x.mean(1),x.std(1)],axis=1)


def eligible_ids(path):
    out=set()
    for b in _get_pyarrow_dataset(path).to_batches(columns=['vehicle_id'],batch_size=4096):
        out.update(str(v) for v in b.column('vehicle_id').to_pylist())
    return out


def arrow_filter(data,ids):
    import pyarrow as pa
    import pyarrow.dataset as ds
    return ds.field('vehicle_id').isin(pa.array(sorted(ids),type=pa.string()).cast(data.schema.field('vehicle_id').type))


def last_windows(path, ids, limit=512):
    # Select eligible vehicles first, then read only their windows.
    selected=set(sorted(set(ids)&eligible_ids(path),key=lambda x:hashlib.sha256(str(x).encode()).hexdigest())[:limit]); out={}
    if not selected: raise ValueError('No selection windows')
    data=_get_pyarrow_dataset(path)
    for b in data.to_batches(columns=['vehicle_id','start_idx','X'],filter=arrow_filter(data,selected),batch_size=256):
        for r in b.to_pylist():
            v=str(r['vehicle_id']); idx=r['start_idx']
            if v not in out or idx>out[v][0]: out[v]=(idx,r['X'])
    return np.asarray([out[v][1] for v in sorted(out)],dtype=np.float32),sorted(out)
