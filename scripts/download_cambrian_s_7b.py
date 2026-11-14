"""Download and verify the official Cambrian-S-7B snapshot via a HF mirror."""
import concurrent.futures
import argparse
import hashlib
import fnmatch
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
from urllib.parse import urlsplit

import requests


REPO = "nyu-visionx/Cambrian-S-7B"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
DEST = Path(__file__).resolve().parents[1] / "models/Cambrian-S-7B"
REPO_TYPE = "model"
EXCLUDES = []
DOWNLOAD_BASE = None


def get_json(url):
    response = requests.get(url, timeout=(20, 90))
    response.raise_for_status()
    return response.json()


def main():
    task = Path(tempfile.mkdtemp(prefix="codex-hf-download-", dir="/tmp"))
    print(f"Temporary downloads: {task}", flush=True)
    api_kind = "datasets" if REPO_TYPE == "dataset" else "models"
    repo_path = f"datasets/{REPO}" if REPO_TYPE == "dataset" else REPO
    metadata = get_json(f"{ENDPOINT}/api/{api_kind}/{REPO}")
    revision = metadata["sha"]
    url = f"{ENDPOINT}/api/{api_kind}/{REPO}/tree/{revision}?recursive=true"
    files = []
    while url:
        response = requests.get(url, timeout=(20, 90))
        response.raise_for_status()
        files.extend(response.json())
        url = response.links.get("next", {}).get("url")
        if url and urlsplit(url).hostname == "huggingface.co":
            parsed = urlsplit(url)
            url = ENDPOINT + parsed.path + ("?" + parsed.query if parsed.query else "")
    files = [f for f in files if f["type"] == "file"
             and not any(fnmatch.fnmatch(f["path"], pattern) for pattern in EXCLUDES)]
    DEST.mkdir(parents=True, exist_ok=True)

    def valid(path, entry):
        if not path.is_file() or path.stat().st_size != entry["size"]:
            return False
        lfs = entry.get("lfs", {})
        expected = lfs.get("oid") or lfs.get("sha256")
        if expected:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
            return digest.hexdigest() == expected.removeprefix("sha256:")
        return True

    def download(entry):
        name = entry["path"]
        final = DEST / name
        if valid(final, entry):
            print(f"Verified existing: {name}", flush=True)
            return
        partial = task / name
        partial.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(8):
            try:
                offset = partial.stat().st_size if partial.exists() else 0
                headers = {"Range": f"bytes={offset}-"} if offset else {}
                base = DOWNLOAD_BASE or f"{ENDPOINT}/{repo_path}/resolve/{revision}"
                url = f"{base}/{name}?download=true&nonce={time.time_ns()}"
                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    mode = "ab" if offset and response.status_code == 206 else "wb"
                    with partial.open(mode) as output:
                        for chunk in response.iter_content(8 * 1024 * 1024):
                            if chunk:
                                output.write(chunk)
                if not valid(partial, entry):
                    partial.unlink(missing_ok=True)
                    raise ValueError(f"Size or SHA256 mismatch: {name}")
                final.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(partial), str(final))
                print(f"Downloaded and verified: {name} ({entry['size']:,} bytes)", flush=True)
                return
            except Exception as error:
                print(f"Retry {attempt + 1}/8 {name}: {error}", flush=True)
                if attempt == 7:
                    raise
                time.sleep(min(2 ** attempt, 30))

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(download, files))
        (DEST / "download_manifest.json").write_text(json.dumps({
            "repo_id": REPO, "revision": revision, "endpoint": ENDPOINT,
            "verified": True, "files": files,
        }, indent=2) + "\n")
    except Exception:
        print(f"Download interrupted; partial files retained: {task}", flush=True)
        raise
    else:
        shutil.rmtree(task)
        print(f"Complete: {DEST} at {revision}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=REPO)
    parser.add_argument("--repo-type", choices=["model", "dataset"], default=REPO_TYPE)
    parser.add_argument("--destination", type=Path, default=DEST)
    parser.add_argument("--exclude", action="append", default=[])
    parser.add_argument("--download-base", help="Alternative file mirror; hashes still come from the official HF snapshot")
    args = parser.parse_args()
    REPO, REPO_TYPE, DEST = args.repo_id, args.repo_type, args.destination.resolve()
    EXCLUDES = args.exclude
    DOWNLOAD_BASE = args.download_base
    main()
