"""Prepare the blinded two-policy author review from reconstructed evidence."""

import json
import random
from pathlib import Path
from .media import decode, render
from .data import digest


def cases():
    rows = map(json.loads, Path("results/decisions.jsonl").read_text().splitlines())
    items = []
    clips = {c["id"]: c for c in json.loads(Path("manifest.json").read_text())["clips"]}
    checked = set()
    for r in rows:
        if (
            r["policy"] not in ("adaptive", "matched")
            or r["split"] != "test"
            or not r["scores"]["caught"]
        ):
            continue
        p = r["prediction"]
        t = p["time"]
        # Prefer the latest view when the closest source time occurs twice.
        _, j, i, pts = min(
            (abs(t - x), -j, i, x)
            for j, q in enumerate(r["reads"])
            for x, i in zip(q["times"], q["indices"])
        )
        src = r["clip_id"] + ".mp4"
        thumb = f"thumbs/{r['run_id']}-{-j}-{i}.jpg"
        source = Path("work") / src
        saved = Path("work") / thumb
        clip = clips[r["clip_id"]]
        if src not in checked:
            if not source.is_file() or digest(source.read_bytes()) != clip["sha256"]:
                raise ValueError(
                    "Run python -m bench acquire to restore the frozen source clips"
                )
            checked.add(src)
        if not saved.exists():
            video = decode(source)
            if video[1] != clip["pts"]:
                raise ValueError("PTS mismatch")
            saved.parent.mkdir(exist_ok=True)
            saved.write_bytes(
                render(video, i, r["reads"][-j]["request"].get("frames") or {})[0]
            )
            del video
        items.append(
            dict(
                run=r["run_id"],
                description=p["description"],
                time=t,
                pts=pts,
                src=src,
                thumb=thumb,
            )
        )
    random.Random(3217).shuffle(items)
    return items


if __name__ == "__main__":
    html = Path(__file__).with_name("citations.html").read_text()
    Path("work/citations.html").write_text(
        html.replace("/*CASES*/", json.dumps(cases()).replace("<", "\\u003c"))
    )
