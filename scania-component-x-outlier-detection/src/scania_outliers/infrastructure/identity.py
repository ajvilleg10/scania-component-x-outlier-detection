"""Study identity and environment provenance."""
import hashlib, json, subprocess, sys, platform, importlib.metadata
from pathlib import Path
import torch
from scania_outliers.infrastructure.artifact_repository import ArtifactRepository

def dump(path, obj):
    path = Path(path)
    return ArtifactRepository(path.parent).write(path.name, obj)


def read(path):
    path = Path(path)
    return ArtifactRepository(path.parent).read(path.name)


def digest(obj): return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:20]


def code_identity():
    root=Path(__file__).resolve().parents[3]
    files=sorted((root/'src').rglob('*.py'))+sorted((root/'scripts').glob('*.py'))+[root/'main.py']
    return digest([(str(p.relative_to(root)),hashlib.sha256(p.read_bytes()).hexdigest()) for p in files])


def environment_record():
    pkgs={}
    for name in ('torch','pyspark','pyarrow','numpy','scikit-learn','optuna','pandas'):
        try: pkgs[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: pkgs[name]=None
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).resolve().parents[3],stderr=subprocess.DEVNULL,text=True).strip()
    except (OSError,subprocess.CalledProcessError): commit=None
    return {'git_commit':commit,'python':sys.version,'platform':platform.platform(),'packages':pkgs,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,'cuda':torch.version.cuda,'code':code_identity()}
