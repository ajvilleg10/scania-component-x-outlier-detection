"""Atomic persistence for trusted local study artifacts."""
import json
from pathlib import Path
import tempfile
import os

class ArtifactRepository:
    def __init__(self, root):
        self.root = Path(root).resolve()

    def path(self, name):
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError('Artifact path escapes repository')
        return path

    def exists(self, name):
        return self.path(name).exists()

    def read(self, name):
        return json.loads(self.path(name).read_text(encoding='utf-8'))

    def write(self, name, value):
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as stream:
                json.dump(value, stream, indent=2, default=str, allow_nan=False)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return path

    def save_binary(self, name, writer):
        path = self.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name, suffix=path.suffix)
        os.close(fd)
        try:
            writer(temporary)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
        return path
