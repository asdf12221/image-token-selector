"""Download and verify the official Qwen2.5-VL-7B-Instruct snapshot via a HF mirror."""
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


REPO = "Qwen/Qwen2.5-VL-7B-Instruct"
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
DEST = Path(__file__).resolve().parents[1] / "models/Qwen2.5-VL-7B-Instruct"
REPO_TYPE = "model"
EXCLUDES = []
DOWNLOAD_BASE = None


def get_json(url):
    response = requests.get(url, timeout=(20, 90))
    response.raise_for_status()
    return response.json()


def main():
    task = args.tmp or Path(tempfile.mkdtemp(prefix="codex-icml2027-qwen25vl-download-", dir="/tmp"))
    task.mkdir(parents=True, exist_ok=True)
    (task/".active").touch()
    os.environ["TMPDIR"] = str(task)
    print(f"Temporary downloads: {task}", flush=True)
    api_kind = "datasets" if REPO_TYPE == "dataset" else "models"
    repo_path = f"datasets/{REPO}" if REPO_TYPE == "dataset" else REPO
    plan_path=task/"download_plan.json"
    plan=json.loads(plan_path.read_text()) if plan_path.exists() else None
    if plan and plan["repo_id"]!=REPO: raise RuntimeError("Resume repository mismatch")
    metadata = {"sha":plan["revision"]} if plan else get_json(f"{ENDPOINT}/api/{api_kind}/{REPO}")
    revision = metadata["sha"]
    url = f"{ENDPOINT}/api/{api_kind}/{REPO}/tree/{revision}?recursive=true"
    files = plan["files"] if plan else []
    while url and not plan:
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
    plan={"repo_id":REPO,"revision":revision,"endpoint":ENDPOINT,"destination":str(DEST),"files":files}
    plan_path.write_text(json.dumps(plan,indent=2)+"\n")
    total_bytes=sum(f["size"] for f in files)
    def status(state):
        downloaded=sum(min(f["size"], (DEST/f["path"]).stat().st_size if (DEST/f["path"]).exists() else (task/f["path"]).stat().st_size if (task/f["path"]).exists() else 0) for f in files)
        data={"repo_id":REPO,"revision":revision,"status":state,"downloaded_bytes":downloaded,"total_bytes":total_bytes,"percent":100*downloaded/total_bytes,"tmp":str(task),"pid":os.getpid(),"updated_at":time.strftime("%F %T")}
        target=DEST/"download_status.json";temp=target.with_suffix(".tmp");temp.write_text(json.dumps(data,indent=2)+"\n");temp.replace(target)
    status("downloading")
    print(f"Pinned snapshot: {revision}; {len(files)} files; {total_bytes:,} bytes",flush=True)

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
        with path.open("rb") as stream:
            digest=hashlib.sha1(f"blob {entry['size']}\0".encode())
            for chunk in iter(lambda:stream.read(1024*1024),b""):digest.update(chunk)
        return digest.hexdigest()==entry["oid"]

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
            pending=set(pool.submit(download,entry) for entry in files)
            while pending:
                finished,pending=concurrent.futures.wait(pending,timeout=10,return_when=concurrent.futures.FIRST_COMPLETED)
                for future in finished:future.result()
                status("downloading")
        (DEST / "download_manifest.json").write_text(json.dumps({
            "repo_id": REPO, "revision": revision, "endpoint": ENDPOINT,
            "verified": True, "files": files,
        }, indent=2) + "\n")
    except Exception:
        status("failed")
        (task/".active").unlink(missing_ok=True)
        print(f"Download interrupted; partial files retained: {task}", flush=True)
        raise
    else:
        status("complete")
        (task/".active").unlink(missing_ok=True)
        for entry in files:
            partial=task/entry["path"]
            if partial.exists():partial.unlink()
        print(f"Complete: {DEST} at {revision}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tmp",type=Path,help="Resume the same task directory under /tmp")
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
