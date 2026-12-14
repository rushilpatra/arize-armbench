"""Build a credential-free two-clip demo from the completed local benchmark."""

import base64
import json
import shutil
from pathlib import Path

from .data import MAN, W, digest
from .report import report, write_viewer
from .study import load, folder

PICKS = ("007067001654260802596", "007074001653003744752")


def build():
    manifest = load(MAN)
    policies = load(folder() / "protocol.json")["policies"]
    tables, finding = report(manifest)
    clips = {c["id"]: c for c in manifest["clips"]}
    out = Path("results")
    demo = Path("demo")
    (demo / "videos").mkdir(parents=True, exist_ok=True)
    out.mkdir(exist_ok=True)
    for c in clips.values():
        if {r["policy"] for r in c["runs"] if not r["error"]} != set(policies):
            raise ValueError(f"Incomplete study for {c['id']}")
    with (out / "decisions.jsonl").open("w") as stream:
        for c in clips.values():
            for row in c["runs"]:
                for call in row["calls"]:
                    for key in ("key", "request_id", "response_id"):
                        call.pop(key, None)
                for read in row["reads"]:
                    for key in ("id", "call_id"):
                        read["request"].pop(key, None)
                export = dict(
                    row,
                    reads=[
                        {k: v for k, v in read.items() if k != "images"}
                        for read in row["reads"]
                    ],
                )
                print(json.dumps(export), file=stream)
    for pick in PICKS:
        src = W / f"{pick}.mp4"
        if digest(src.read_bytes()) != clips[pick]["sha256"]:
            raise ValueError(f"Checksum mismatch for {pick}")
        shutil.copyfile(src, demo / "videos" / src.name)
        for row in clips[pick]["runs"]:
            del row["calls"]
            for read in row["reads"]:
                read["request"] = {
                    k: v
                    for k, v in read["request"].items()
                    if k
                    in ("type", "start_seconds", "end_seconds", "frames", "compression")
                }
                read["images"] = [
                    "data:image/jpeg;base64,"
                    + base64.b64encode((W / image).read_bytes()).decode()
                    for image in read["images"]
                ]
    for table in ("test-outcomes.csv", "test-paired.csv", "review-template.csv"):
        shutil.copyfile(W / table, out / table)
    shutil.copyfile(folder() / "protocol.json", out / "protocol.json")
    # Retain the study-wide tables and restrict playback to the two examples.
    manifest["clips"] = [clips[pick] for pick in PICKS]
    manifest["caption"] = "Two example clips · Results across 30 held-out transfers"
    manifest["video_prefix"] = "videos/"
    write_viewer(demo / "index.html", manifest, tables, finding)


if __name__ == "__main__":
    build()
