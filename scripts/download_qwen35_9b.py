"""Download official weights, keeping temporary files under /tmp."""
import os
from pathlib import Path
import shutil
import tempfile

if __name__ == '__main__':
    destination = Path(__file__).resolve().parents[1] / 'models/Qwen3.5-9B'
    if destination.exists():
        raise SystemExit(f'Destination already exists; inspect before replacing: {destination}')
    task = Path(tempfile.mkdtemp(prefix='codex-qwen35-9b-', dir='/tmp'))
    os.environ['TMPDIR'] = str(task)
    os.environ['MODELSCOPE_CACHE'] = str(task / 'cache')
    tempfile.tempdir = str(task)
    print(f'Temporary directory: {task}', flush=True)
    from modelscope import snapshot_download
    try:
        snapshot_download(
            'Qwen/Qwen3.5-9B',
            cache_dir=str(task / 'cache'),
            local_dir=str(task / 'downloads' / 'Qwen3.5-9B'),
            max_workers=4,
        )
        shutil.move(str(task / 'downloads' / 'Qwen3.5-9B'), str(destination))
    except Exception:
        print(f'Download failed; temporary files retained for inspection: {task}', flush=True)
        raise
    else:
        shutil.rmtree(task)
        print(f'Model downloaded to {destination}')
