"""Download the official Qwen3.5-9B-Base Top-50 SAEs with verified, resumable transfers.

The task directory must contain metadata.json and network.json prepared from the
official Hugging Face API. Credentials and partial downloads stay in that
private temporary directory; completed files are verified before being reported.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
REPO = 'Qwen/SAE-Res-Qwen3.5-9B-Base-W64K-L0_50'
REVISION = '7bb2370d360e566b2d8acb8b3d15a0b2b88f52a8'
DEST = ROOT / 'models' / 'SAE-Res-Qwen3.5-9B-Base-W64K-L0_50'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 * 1024 * 1024):
            h.update(block)
    return h.hexdigest()


def valid(path, entry):
    if not path.is_file() or path.stat().st_size != entry['size']:
        return False
    if 'lfs' in entry:
        return sha256(path) == entry['lfs']['sha256']
    data = path.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode() + data).hexdigest() == entry['blobId']


def write_status(task, state):
    # Atomic temporary status is within the task's private temporary directory.
    tmp = task / 'status.next.json'
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(task / 'status.json')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--task-dir', type=Path, required=True)
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    task = args.task_dir.resolve()
    if not task.name.startswith('codex-icml2027-qwen-sae-') or task.parent != Path('/tmp'):
        raise SystemExit('Task directory must be a private /tmp/codex-icml2027-qwen-sae-* directory')
    if not (task / '.active').exists():
        raise SystemExit('Task directory has no .active marker')
    meta = json.loads((task / 'metadata.json').read_text())
    if meta.get('id') != REPO or meta.get('sha') != REVISION:
        raise SystemExit('Official model ID or pinned revision does not match')
    entries = meta['siblings']
    if len(entries) != 37 or sum(f['size'] for f in entries) != 68728572253:
        raise SystemExit('Unexpected official file list or size')
    if any(Path(f['rfilename']).name != f['rfilename'] for f in entries):
        raise SystemExit('Unexpected path in repository')
    net = json.loads((task / 'network.json').read_text())
    proxy = f"http://127.0.0.1:{int(net['proxy_port'])}"
    partial = task / 'downloads'
    partial.mkdir(exist_ok=True)
    DEST.mkdir(exist_ok=True)
    manifest = {'repository': REPO, 'revision': REVISION, 'expected_bytes': sum(f['size'] for f in entries),
                'base_model': 'Qwen/Qwen3.5-9B-Base', 'width': 65536, 'top_k': 50,
                'layers': 32, 'hook_point': 'language-model residual stream',
                'files': entries}
    manifest_path = DEST / 'download_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise SystemExit('Existing destination manifest does not match this revision')
    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    state = {'status':'running', 'repository':REPO, 'revision':REVISION, 'expected_files':len(entries),
             'expected_bytes':manifest['expected_bytes'], 'completed':[], 'failed':{}, 'updated_at':time.time()}
    write_status(task, state)

    def download(entry):
        name = entry['rfilename']
        final = DEST / name
        if valid(final, entry):
            return name, 'already verified'
        # Only files in our explicitly identified destination are overwritten.
        path = partial / (name + '.part')
        url = f'https://huggingface.co/{REPO}/resolve/{REVISION}/{name}'
        session = requests.Session()
        session.trust_env = False
        session.proxies.update({'http':proxy, 'https':proxy})
        failures = 0
        while failures < 30:
            offset = 0
            try:
                offset = path.stat().st_size if path.exists() else 0
                if offset > entry['size']:
                    path.unlink()
                    offset = 0
                if offset < entry['size']:
                    headers = {'Range':f'bytes={offset}-'} if offset else {}
                    with session.get(url, headers=headers, stream=True, timeout=(25,90)) as response:
                        response.raise_for_status()
                        if offset:
                            content_range = response.headers.get('Content-Range', '')
                            if response.status_code != 206 or not content_range.startswith(f'bytes {offset}-'):
                                raise ValueError('server did not honor the resume offset')
                        with path.open('ab' if offset else 'wb') as output:
                            for chunk in response.iter_content(1024 * 1024):
                                if chunk:
                                    output.write(chunk)
                if not valid(path, entry):
                    if path.exists() and path.stat().st_size == entry['size']:
                        path.unlink()
                    raise ValueError('size or content checksum mismatch')
                # The working file has been checksum-verified in /tmp. Copy it
                # into its final location, then verify again before reporting.
                shutil.copyfile(path, final)
                if not valid(final, entry):
                    raise ValueError('destination copy failed checksum')
                path.unlink()
                return name, 'downloaded and verified'
            except (requests.RequestException, OSError, ValueError) as exc:
                size = path.stat().st_size if path.exists() else 0
                # A flaky proxy can interrupt a transfer many times even while
                # every attempt makes useful progress. Only limit consecutive
                # attempts without progress; verify the full file afterwards.
                failures = 0 if size > offset else failures + 1
                print(f'{name}: no-progress retries={failures}; partial={size}; {type(exc).__name__}', flush=True)
                time.sleep(min(60, failures * 3))
        raise RuntimeError(f'{name}: retry limit reached')

    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(download, entry):entry for entry in entries}
            for future in as_completed(futures):
                entry = futures[future]
                try:
                    name, outcome = future.result()
                    print(name, outcome, flush=True)
                    state['completed'].append(name)
                except Exception as exc:
                    state['failed'][entry['rfilename']] = type(exc).__name__
                    print(entry['rfilename'], 'FAILED:', type(exc).__name__, flush=True)
                state['updated_at'] = time.time()
                write_status(task, state)
        state['status'] = 'complete' if not state['failed'] and len(state['completed']) == len(entries) else 'failed'
    except BaseException:
        state['status'] = 'interrupted'
        raise
    finally:
        state['updated_at'] = time.time()
        write_status(task, state)
        (DEST/'download_status.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n')
        if state['status'] != 'running':
            (task/'.active').unlink(missing_ok=True)
            try:
                pid = int((task/'proxy.pid').read_text())
                command = Path(f'/proc/{pid}/cmdline').read_bytes()
                if b'verge-mihomo' in command and str(task).encode() in command:
                    os.kill(pid, signal.SIGTERM)
            except (OSError, ValueError):
                pass
    if state['status'] != 'complete':
        raise SystemExit(1)
    shutil.rmtree(task)


if __name__ == '__main__':
    main()
