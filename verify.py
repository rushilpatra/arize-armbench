"""Check the submitted study offline, without access to Phoenix, AX or OpenAI."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from bench import model, media, report

RESULTS = Path(__file__).resolve().parent / "results"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_ai_review(rows):
    eligible = {r["run_id"]: r for r in rows if r["split"] == "test"
                and r["policy"] in ("adaptive", "matched") and r["scores"]["caught"]}
    with (RESULTS / "armbench-ai-citation-review.csv").open(encoding="utf-8-sig") as f:
        ratings = list(csv.DictReader(f))
    check(len(ratings) == len(eligible) == 30 and
          {a["run_id"] for a in ratings} == set(eligible), "AI review coverage")
    check(len({r["clip_id"] for r in eligible.values()}) == 15, "AI review clips")
    counts = Counter()
    for a in ratings:
        r = eligible[a["run_id"]]
        p = r["prediction"]
        nearest = min((t for q in r["reads"] for t in q["times"]),
                      key=lambda t: abs(t - p["time"]))
        check(a["clip_id"] == r["clip_id"] and a["claim"] == p["description"]
              and float(a["cited_seconds"]) == p["time"]
              and float(a["delivered_seconds"]) == nearest, "AI citation mismatch")
        check(a["reviewer_type"] == "AI" and a["reviewer"] == "ChatGPT"
              and a["visual_evidence"].strip(), "AI review attribution")
        counts[r["policy"], a["visible"], a["helpful"]] += 1
    check(counts == Counter({
        ("adaptive", "yes", "yes"): 5, ("adaptive", "unclear", "yes"): 7,
        ("adaptive", "unclear", "unclear"): 3, ("matched", "yes", "yes"): 10,
        ("matched", "unclear", "yes"): 5,
    }), "AI review summary")
    print("Verified 30 AI citation records on 15 clips. No human ratings included.")


def verify():
    clips = json.loads((RESULTS.parent / "manifest.json").read_text())["clips"]
    protocol = json.loads((RESULTS / "protocol.json").read_text())
    rows = list(map(json.loads, (RESULTS / "decisions.jsonl").read_text().splitlines()))
    by_id = {c["id"]: c for c in clips}
    pairs = {(r["clip_id"], r["policy"]): r for r in rows}
    check(
        len(clips) == len(by_id) == len({c["sha256"] for c in clips}) == 36,
        "Duplicate clip",
    )
    check(
        Counter((c["split"], c["ref"]["label"]) for c in clips)
        == {(s, y): n for s, n in (("train", 2), ("test", 10)) for y in model.LABELS},
        "Coverage",
    )
    check(
        protocol["prompt"] == model.PROMPT
        and protocol["config"] == model.CONFIG
        and protocol["onset_tolerance"] == 0.5,
        "Protocol",
    )
    check(
        len(rows) == len(pairs) == 216
        and set(pairs) == {(k, p) for k in by_id for p in protocol["policies"]},
        "Incomplete comparison",
    )
    for key in ["run_id", "trace_id"]:
        check(len({r[key] for r in rows}) == len(rows), key)
    for r in rows:
        k, p = r["clip_id"], r["policy"]
        c = by_id[k]
        tag = f"{k} {p}"
        check(
            r["split"] == c["split"]
            and r["version"] == model.VERSION
            and r["error"] is None
            and r["model"] == model.CONFIG["model"],
            tag,
        )
        check(
            r["duration"] == c["meta"]["duration_seconds"]
            and r["scores"] == model.score(c["ref"], r["prediction"], r["duration"]),
            tag + " score",
        )
        times = []
        for read in r["reads"]:
            req = read["request"]
            if req["type"] == "video_metadata_call":
                chosen = []
            elif p == "adaptive":
                chosen = media.indices(
                    c["pts"],
                    req["start_seconds"],
                    min(req["end_seconds"], r["duration"]),
                    fps=req["frames"]["fps"],
                )
            else:
                chosen = model.sample(
                    (c["meta"], c["pts"], None), p, pairs[k, "adaptive"]["count"]
                )
            check(
                chosen == read["indices"]
                and [c["pts"][i] for i in chosen] == read["times"]
                and len(chosen) == read["count"],
                tag + " timestamps",
            )
            times.extend(read["times"])
        check(
            len(times) == r["count"] and len(times) - len(set(times)) == r["repeated"],
            tag + " count",
        )
        if p == "matched":
            check(r["count"] == pairs[k, "adaptive"]["count"], tag + " matching")
        check(
            sum(x["usage"]["input_tokens"] for x in r["calls"]) == r["tokens"],
            tag + " usage",
        )
        for call in r["calls"]:
            check(
                call["status"] == 200
                and math.isclose(model.cost(call["usage"]), call["usd"]),
                tag + " pricing",
            )
        check(math.isclose(sum(x["usd"] for x in r["calls"]), r["usd"]), tag + " total")
    verify_ai_review(rows)
    test = [r for r in rows if r["split"] == "test"]
    tables = report.summary(test, {k: c["ref"] for k, c in by_id.items()})
    for name, table in zip(("outcomes", "paired"), tables):
        with (RESULTS / f"test-{name}.csv").open() as f:
            check(
                list(csv.reader(f))[1:] == [list(map(str, line)) for line in table],
                name,
            )
    receipt = json.loads((RESULTS / "ax-verification.json").read_text())
    check(len(receipt) == 2, "AX receipt size")
    for k in ("007074001653003744752", "007067001654260802596"):
        r = pairs[k, "adaptive"]
        entry = next((a for a in receipt if a["clip_id"] == k), None)
        check(entry and entry["reads_verified"] and entry["transfer_verified"], k + " AX receipt")
        check(entry["trace_id"] == r["trace_id"] and entry["run_id"] == r["run_id"], k + " AX identity")
        expected = Counter(q["request"]["type"] for q in r["reads"])
        expected.update({"responses.create": len(r["calls"]), "transfer.decision": 1})
        check(entry["spans"] == dict(expected), k + " AX span counts")
        check(entry["expected_transfer"] == ("caught" if r["scores"]["caught"] else "miss"), k + " AX outcome")
        check(
            hashlib.sha256((RESULTS.parent / "demo" / "videos" / f"{k}.mp4").read_bytes()).hexdigest()
            == by_id[k]["sha256"],
            k + " video",
        )
    print(
        f"Verified {len(rows)} decisions, {sum(len(r['calls']) for r in rows)} calls, both demo videos, both test tables and two saved AX checks."
    )
    print(f"Usage-derived cost USD {sum(r['usd'] for r in rows):.6f}")
    print(report.takeaway(test, {k: c["ref"] for k, c in by_id.items()}, 30))


if __name__ == "__main__":
    verify()
