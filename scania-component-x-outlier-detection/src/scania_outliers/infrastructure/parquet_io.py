"""Bounded Parquet writing; stage locally before publishing to mounted Drive."""
import shutil
import tempfile
from pathlib import Path


def parquet_ready(path):
    path = Path(path)
    files = list(path.glob('*.parquet'))
    return (path / '_SUCCESS').is_file() and bool(files) and all(p.stat().st_size > 0 for p in files)


def write_parquet_bounded(df, output, block_mb=16):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def write(target):
        (df.write.mode('overwrite').option('compression', 'snappy')
         .option('parquet.block.size', int(block_mb) * 1024 * 1024)
         .option('parquet.page.size', 256 * 1024)
         .parquet(str(target)))
        if not parquet_ready(target):
            raise RuntimeError(f'Incomplete Parquet output: {target}')
    # Drive FUSE is not used for Spark shuffle or task output. A local
    # temporary directory is cleaned on normal failure; the published marker
    # is copied last, so partial uploads never become valid cache entries.
    if str(output.resolve()).startswith('/content/drive/'):
        with tempfile.TemporaryDirectory(prefix='scania_parquet_', dir='/content') as tmp:
            local = Path(tmp) / 'data'
            write(local)
            if output.exists():
                shutil.rmtree(output)
            output.mkdir(parents=True)
            for item in sorted(local.glob('*.parquet')):
                target = output / item.name
                shutil.copyfile(item, target)
                if target.stat().st_size != item.stat().st_size:
                    raise OSError(f'Incomplete Drive copy: {target}')
            (output / '_SUCCESS').touch()
    else:
        write(output)


def local_window_mirror(source):
    """Best-effort single-entry local cache; Drive remains the source of truth."""
    import hashlib
    import json
    source = Path(source).resolve()
    if not str(source).startswith('/content/drive/'):
        return source
    # Use per-study namespace; no cross-study or cross-process writers are supported.
    root = Path('/content/scania_window_cache') / hashlib.sha256(str(source.parent.parent.parent).encode()).hexdigest()[:20]
    root.mkdir(parents=True, exist_ok=True)
    target = root / source.parent.name
    manifest = target / 'mirror.json'
    try:
        files = {f'{split}/{p.name}': [p.stat().st_size, p.stat().st_mtime_ns]
                 for split in ('train', 'validation') for p in (source / split).glob('*.parquet')}
        if not files or not all(parquet_ready(source / split) for split in ('train', 'validation')):
            return source
        if manifest.is_file() and json.loads(manifest.read_text()) == files and all(
                (target / name).is_file() and (target / name).stat().st_size == info[0] for name, info in files.items()):
            return target
        for old in root.iterdir():
            if old.is_dir(): shutil.rmtree(old)
        # Keep space for Spark spills and the next preparation.
        if sum(info[0] for info in files.values()) + 8 * 1024**3 > shutil.disk_usage(root).free:
            print('[CACHE] Local disk capacity insufficient; streaming windows from Drive.', flush=True)
            return source
        for name, info in files.items():
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dest)
            if dest.stat().st_size != info[0]: raise OSError('Incomplete local copy')
        manifest.write_text(json.dumps(files, sort_keys=True))
        print(f'[CACHE] Local training windows: {target}', flush=True)
        return target
    except (OSError, ValueError, TypeError):
        shutil.rmtree(target, ignore_errors=True)
        print('[CACHE] Local mirror unavailable; streaming windows from Drive.', flush=True)
        return source


def clear_local_window_mirror(source):
    import hashlib
    source = Path(source).resolve()
    if str(source).startswith('/content/drive/'):
        root = Path('/content/scania_window_cache') / hashlib.sha256(str(source.parent.parent.parent).encode()).hexdigest()[:20]
        shutil.rmtree(root, ignore_errors=True)
