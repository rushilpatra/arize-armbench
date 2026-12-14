"""Post hoc replay. Each recorded non-final adaptive turn invoked one tool."""

import csv
import json
from pathlib import Path
from statistics import median

from .model import score


def replay(agent, fixed):
    if agent["clip_id"] != fixed["clip_id"] or agent["error"] or fixed["error"]:
        raise ValueError("Need successful paired decisions")
    reads = agent["reads"]
    if len(agent["calls"]) != len(reads) + 1 or [
        r["request"]["type"] for r in reads
    ] != ["video_metadata_call"] + ["video_read_call"] * (len(reads) - 1):
        raise ValueError("Expected metadata then one read per non-final turn")
    # Turn 4 either answers or requests a third visual read. Pay for it in both cases.
    if len(reads) <= 3:
        return agent, agent["calls"], reads
    return fixed, agent["calls"][:4] + fixed["calls"], reads[:3] + fixed["reads"]


def compare(rows, clips):
    index = {(r["clip_id"], r["policy"]): r for r in rows}
    for c in clips:
        k = c["id"]
        a = index[k, "adaptive"]
        b = index[k, "2fps"]
        final, calls, reads = replay(a, b)
        # Only model request time and local tool time are measured comparably.
        for method, out, spent, seen in [
            ("adaptive", a, a["calls"], a["reads"]),
            ("2fps", b, b["calls"], b["reads"]),
            ("cap2", final, calls, reads),
        ]:
            scores = score(c["ref"], out["prediction"], out["duration"])
            yield dict(
                split=c["split"],
                pick=k,
                method=method,
                decision_from=out["policy"],
                label=out["prediction"]["label"],
                time=out["prediction"]["time"],
                caught=scores["caught"],
                subtype=scores["subtype"],
                localized=scores["localized"],
                false_alarm=scores["false_alarm"],
                abstain=scores["abstain"],
                calls=len(spent),
                frames=sum(r["count"] for r in seen),
                seconds=sum(x["seconds"] for x in spent + seen),
                usd=sum(x["usd"] for x in spent),
            )


def main():
    rows = list(map(json.loads, Path("results/decisions.jsonl").read_text().splitlines()))
    clips = json.loads(Path("manifest.json").read_text())["clips"]
    results = list(compare(rows, clips))
    with Path("results/exploratory.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    for split in ("train", "test"):
        for m in ("adaptive", "2fps", "cap2"):
            part = [r for r in results if r["method"] == m and r["split"] == split]
            seconds = sorted(x["seconds"] for x in part)
            print(
                split,
                m,
                "fallback",
                sum(
                    x["decision_from"] != m and x["decision_from"] == "2fps"
                    for x in part
                ),
                {
                    k: round(sum(x[k] or 0 for x in part), 5)
                    for k in (
                        "caught",
                        "subtype",
                        "false_alarm",
                        "localized",
                        "abstain",
                        "calls",
                        "frames",
                        "usd",
                        "seconds",
                    )
                },
                "median",
                round(median(seconds), 2),
                "max",
                round(max(seconds), 2),
            )
        for k in {r["pick"] for r in results if r["split"] == split}:
            a, b, c = [r for r in results if r["pick"] == k]
            if a["label"] != c["label"] or a["localized"] != c["localized"]:
                print(k, a["label"], c["label"], a["localized"], c["localized"])


if __name__ == "__main__":
    main()
