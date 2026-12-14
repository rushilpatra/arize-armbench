import csv
import gzip
import hashlib
import json
import os
import re
import tarfile
from pathlib import Path
from collections import Counter
import requests
from .media import decode

W = Path("work")
MAN = Path("manifest.json")
REPO = "amazon/armbench-defect-video"
LABELS = ["normal", "open", "deconstruction"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False))
    tmp.replace(path)


def fetch(rev, name, limit, prefix=False):
    path = W / rev / (Path(name).name + ("." + str(limit) if prefix else ""))
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Accept-Encoding": "identity"}
    if prefix:
        headers["Range"] = f"bytes=0-{limit-1}"
    with requests.get(
        f"https://huggingface.co/datasets/{REPO}/resolve/{rev}/{name}",
        headers=headers,
        stream=True,
        timeout=90,
    ) as r:
        r.raise_for_status()
        if r.status_code == 206 and not r.headers["Content-Range"].startswith(
            "bytes 0-"
        ):
            raise ValueError("Unexpected range")
        tmp = path.with_suffix(".partial")
        with tmp.open("wb") as f:
            while f.tell() < limit:
                data = r.raw.read(min(1024**2, limit - f.tell()))
                if not data:
                    break
                f.write(data)
            if prefix and f.tell() != limit:
                raise ValueError("Short download")
            if not prefix and f.tell() == limit:
                raise ValueError("Metadata too large")
        tmp.replace(path)
    return path


def members(path):
    # tar streaming mode may buffer beyond a complete member. Never yield a partial file.
    with (
        gzip.open(path) as stream,
        tarfile.open(fileobj=stream, mode="r|", bufsize=512) as archive,
    ):
        try:
            for m in archive:
                name = Path(m.name)
                if m.isfile() and name.suffix.lower() == ".mp4":
                    if not re.fullmatch(r"[\w.-]+", name.stem) or m.size > 64 * 1024**2:
                        raise ValueError("Unexpected member")
                    b = archive.extractfile(m).read()
                    if len(b) == m.size:
                        yield name.stem, b
        except EOFError:
            return
        except tarfile.ReadError as e:
            if "unexpected end" not in str(e):
                raise


def label(x):
    x = str(x).strip().lower()
    return (
        "normal" if x in ("no damage", "nominal", "normal", "none", "no defect") else x
    )


def reference(row, pts):
    y = label(row["label"])
    events = row.get("annotations") or []
    flags = []
    valid = []
    for event in events:
        kind = label(event.get("label"))
        if kind == "nan" and event.get("frame_idx") is None:
            continue
        if kind == "normal":
            continue
        if kind != y:
            flags.append("conflicting event")
            continue
        i = event.get("frame_idx")
        if isinstance(i, float) and i.is_integer():
            i = int(i)
        if type(i) is not int or not 0 <= i < len(pts):
            flags.append("invalid index")
        else:
            valid.append(i)
    if y != "normal" and len(valid) != 1:
        flags.append("multiple or missing")
    return dict(
        label=y,
        onset=pts[valid[0]] if valid and not flags else None,
        flags=flags,
        events=events,
    )


def acquire():
    W.mkdir(exist_ok=True)
    old = json.loads(MAN.read_text()) if MAN.exists() else None
    if old and all(
        (W / (c["id"] + ".mp4")).exists()
        and digest((W / (c["id"] + ".mp4")).read_bytes()) == c["sha256"]
        for c in old["clips"]
    ):
        return old
    if old:
        rev, limit = old["revision"], old["bytes"]
    else:
        resp = requests.get("https://huggingface.co/api/datasets/" + REPO, timeout=30)
        resp.raise_for_status()
        rev = resp.json()["sha"]
        limit = int(os.getenv("PREFIX_MIB", "4096")) * 1024**2
    if not 0 < limit <= 8192 * 1024**2:
        raise ValueError("1–8192 MiB allowed")

    def meta(name):
        return fetch(rev, "annotations/" + name, 32 * 1024**2)

    ann = {
        str(r["id"]): r
        for r in map(
            json.loads, meta("video_annotations_104075.jsonl").read_text().splitlines()
        )
    }
    # Use the publisher's normalized split labels, keeping raw events for auditing.
    import pyarrow.parquet as pq

    canonical = {}
    splits = {}
    for s, count in [("train", 8757), ("test", 11251)]:
        ids = {
            Path(cell.strip()).stem
            for line in csv.reader(meta(s + ".csv").read_text().splitlines())
            for cell in line
        } & ann.keys()
        if len(ids) != count or ids & splits.keys():
            raise ValueError(f"Check {s} split join: {len(ids)}")
        labels = pq.read_table(
            fetch(rev, f"labels/{s}-00000-of-00001.parquet", 32 * 1024**2),
            columns=["pick_id", "label"],
        ).to_pylist()
        normalized = {str(r["pick_id"]): label(r["label"]) for r in labels}
        if normalized.keys() != ids or len(labels) != len(ids):
            raise ValueError("Parquet split disagreement")
        canonical.update(normalized)
        splits.update(dict.fromkeys(ids, s))
    archive = fetch(rev, "archive/armbench-defects-video-0.1.tar.gz", limit, True)
    coverage = Counter()
    clips = []
    counts = Counter()
    seen = set()
    rejected = {}
    for key, blob in members(archive):
        if key in seen:
            raise ValueError("duplicate pick")
        seen.add(key)
        s = splits.get(key, "outside")
        row = ann[key]
        y = canonical.get(key, label(row["label"]))
        coverage[s + "/" + y] += 1
        if s == "outside" or counts[s, y] >= (2 if s == "train" else 10):
            continue
        if y not in LABELS:
            raise ValueError(f"unknown class {y}")
        checksum = digest(blob)
        if any(c["sha256"] == checksum for c in clips):
            rejected[key] = "duplicate media"
            continue
        path = W / (key + ".mp4")
        path.write_bytes(blob)
        try:
            info, pts, raw = decode(path)
            del raw
        except Exception as exc:
            rejected[key] = type(exc).__name__
            continue
        clips.append(
            dict(
                id=key,
                split=s,
                sha256=checksum,
                meta=info,
                frames=len(pts),
                pts=pts,
                ref=reference(dict(row, label=y), pts),
                original_label=row["label"],
            )
        )
        counts[s, y] += 1
    manifest = dict(
        repo=REPO,
        revision=rev,
        bytes=limit,
        selection="first decodable silent unique picks per class, 2 train and 10 test, archive order",
        coverage=dict(coverage),
        rejected=rejected,
        clips=clips,
    )
    print(coverage, counts)
    save(W / "coverage.json", manifest)
    if old and old != manifest:
        raise ValueError("Reconstruction differs from frozen manifest")
    if not any(c["split"] == "train" for c in clips):
        raise ValueError(
            "No development picks. Inspect work/coverage.json and expand PREFIX_MIB"
        )
    if not old:
        save(MAN, manifest)
    return manifest
