"""Vehicle-level references and deterministic validation partitions."""
import csv
from pathlib import Path
from sklearn.model_selection import train_test_split

def label_file(cfg, split):
    name = cfg['dataset']['files'][split+'_labels']
    for key in ('raw_dir','raw_dir_alternative'):
        if cfg['paths'].get(key):
            p = Path(cfg['paths'][key])/name
            if p.is_file(): return p
    raise FileNotFoundError(name)


def labels(cfg, split):
    with label_file(cfg,split).open(newline='', encoding='utf-8-sig') as f:
        out = {}
        for r in csv.DictReader(f):
            v=str(r['vehicle_id']); c=int(float(r['class_label']))
            if c not in range(5) or (v in out and out[v]!=c): raise ValueError('Invalid/conflicting class labels')
            out[v]=c
        return out


def partition(ref, seed=42):
    ids=sorted(ref); y=[int(ref[v]>0) for v in ids]
    early, rest=train_test_split(ids,train_size=.4,random_state=seed,stratify=y)
    sel, cal=train_test_split(rest,train_size=.5,random_state=seed,stratify=[int(ref[v]>0) for v in rest])
    return {'early': sorted(v for v in early if ref[v]==0), 'selection':sorted(v for v in sel if ref[v]==0), 'calibration':sorted(cal), 'early_all':sorted(early),'selection_all':sorted(sel)}
