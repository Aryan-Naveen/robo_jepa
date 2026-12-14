#!/usr/bin/env python
"""Fetch the raw DROID 1.0.1 episodes of the holdout the team's prediction-error numbers use (lab REAL, building
"setup room"; scripts/evals/eval_droid_holdout.py) from the public bucket gs://gresearch/robotics/droid_raw/1.0.1.

    python envs/fetch_droid_holdout.py list      --raw data/droid_raw          # object listing -> listing.json
    python envs/fetch_droid_holdout.py metadata  --raw data/droid_raw          # every REAL episode's metadata_*.json
    python envs/fetch_droid_holdout.py episodes  --raw data/droid_raw [--max N] # trajectory.h5 + mono MP4s, holdout only
    python scripts/data_processing/convert_droid.py --src data/droid_raw --dst data/droid

Only what convert_droid.py reads is downloaded: trajectory.h5, metadata_*.json and recordings/MP4/<serial>.mp4 (no
SVO, no stereo MP4). Anonymous HTTPS; nothing but the object path is sent.
"""
import argparse
import json
import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET, PREFIX = "gresearch", "robotics/droid_raw/1.0.1/"
LAB, BUILDING = "REAL", "setup room"
MONO = re.compile(r"/recordings/MP4/\d+\.mp4$")


def listing(lab):
    items, token = [], None
    while True:
        q = {"prefix": f"{PREFIX}{lab}/", "fields": "items(name,size),nextPageToken", "maxResults": "1000"}
        if token:
            q["pageToken"] = token
        with urllib.request.urlopen(f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o?"
                                    + urllib.parse.urlencode(q), timeout=120) as r:
            page = json.load(r)
        items += [(i["name"][len(PREFIX):], int(i["size"])) for i in page.get("items", [])]
        token = page.get("nextPageToken")
        if len(items) % 20000 < 1000:
            print(f"listed {len(items)} objects", flush=True)
        if not token:
            return items


def fetch(job):
    name, size, dest = job
    path = dest / name
    if path.exists() and path.stat().st_size == size:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    url = f"https://storage.googleapis.com/{BUCKET}/{urllib.parse.quote(PREFIX + name)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            if tmp.stat().st_size == size:
                tmp.replace(path)
                return size
        except Exception as exc:  # noqa: BLE001  retried; reported after the last attempt
            err = exc
    print(f"FAILED {name}: {err}", file=sys.stderr, flush=True)
    return 0


def download(jobs, workers):
    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(fetch, jobs), 1):
            done += n
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} files, {done / 2**30:.2f} GiB fetched", flush=True)


def episode_of(name):
    return name.rsplit("/recordings/", 1)[0] if "/recordings/" in name else name.rsplit("/", 1)[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("list", "metadata", "episodes"))
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--max", type=int, help="episodes: at most this many holdout episodes (sorted by name)")
    a = p.parse_args()
    a.raw.mkdir(parents=True, exist_ok=True)
    index = a.raw / "listing.json"
    if a.step == "list":
        items = listing(LAB)
        index.write_text(json.dumps(items))
        print(f"{len(items)} objects, {sum(s for _, s in items) / 2**40:.2f} TiB in {LAB}")
        return
    items = json.loads(index.read_text())
    if a.step == "metadata":
        download([(n, s, a.raw) for n, s in items if re.search(r"/metadata_[^/]*\.json$", n)], a.workers)
        return
    holdout = set()
    for meta in a.raw.glob(f"{LAB}/*/*/*/metadata_*.json"):
        if json.loads(meta.read_text()).get("building") == BUILDING:
            holdout.add(str(meta.parent.relative_to(a.raw)))
    chosen = sorted(holdout)[:a.max] if a.max else sorted(holdout)
    keep = set(chosen)
    jobs = [(n, s, a.raw) for n, s in items if episode_of(n) in keep
            and (n.endswith("/trajectory.h5") or MONO.search(n) or "/metadata_" in n)]
    print(f"{len(holdout)} holdout episodes ({BUILDING!r}); fetching {len(chosen)}: {len(jobs)} files, "
          f"{sum(s for _, s, _ in jobs) / 2**30:.1f} GiB", flush=True)
    download(jobs, a.workers)


if __name__ == "__main__":
    main()
