"""Read-only AX verification for the two original adaptive demo runs."""

from collections import Counter
from datetime import datetime, timezone, timedelta
import json
import os
from pathlib import Path

from .observe import PROJECT, attributes, decoded, matches, same_run

PICKS = ("007074001653003744752", "007067001654260802596")


def check(row, spans):
    related = [s for s in spans if same_run(s, row)]
    root = next(
        (s for s in related if s.name == "transfer.decision" and matches(s, row)), None
    )
    if root is None:
        raise ValueError("Decision span missing")
    if any(
        attributes(s).get("clip_id") != row["clip_id"]
        or attributes(s).get("policy") != "adaptive"
        for s in related
    ):
        raise ValueError("Clip or policy mismatch")
    kinds = Counter(s.name for s in related)
    if (
        kinds["responses.create"] != len(row["calls"])
        or kinds["video_metadata_call"] != 1
    ):
        raise ValueError(f"Incomplete trace {dict(kinds)}")
    expected = [q for q in row["reads"] if q["request"]["type"] == "video_read_call"]
    if kinds["video_read_call"] != len(expected):
        raise ValueError("Wrong number of video reads")
    for s in related:
        if s.name != "video_read_call":
            continue
        a = attributes(s)
        req = decoded(a.get("request"))
        for q in expected:
            if (
                decoded(a.get("times")) == q["times"]
                and decoded(a.get("count")) == q["count"]
                and isinstance(req, dict)
                and all(
                    req.get(k) == q["request"].get(k)
                    for k in ("start_seconds", "end_seconds", "frames")
                )
            ):
                expected.remove(q)
                break
        else:
            raise ValueError("Read timestamps, count or request differ")
    label = "miss" if row["scores"]["miss"] else "caught"
    verified = any(
        e.name == "Transfer" and e.label == label and e.score == int(label == "caught")
        for e in root.evaluations or []
    )
    return dict(
        clip_id=row["clip_id"],
        trace_id=row["trace_id"],
        run_id=row["run_id"],
        spans=dict(kinds),
        reads_verified=True,
        expected_transfer=label,
        transfer_verified=verified,
    )


def query(client, space, row):
    start = datetime.fromtimestamp(row["started"], timezone.utc)
    args = dict(
        project=PROJECT,
        space=space,
        start_time=start - timedelta(seconds=3),
        end_time=start + timedelta(seconds=row["seconds"] + 3),
        limit=100,
    )
    unique = {}
    for _ in range(20):
        page = client.spans.list(**args)
        for s in page.spans or []:
            if s.context and s.context.trace_id == row["trace_id"]:
                unique[s.context.span_id] = s
        if not page.pagination or not page.pagination.next_cursor:
            return list(unique.values())
        args["cursor"] = page.pagination.next_cursor
    raise ValueError("Too many pages")


def main():
    from arize import ArizeClient

    client = ArizeClient(api_key=os.environ["ARIZE_API_KEY"])
    space = os.environ["ARIZE_SPACE_ID"]
    rows = {
        r["clip_id"]: r
        for r in map(json.loads, Path("results/decisions.jsonl").read_text().splitlines())
        if r["policy"] == "adaptive"
    }
    results = []
    for pick in PICKS:
        row = rows[pick]
        try:
            result = check(row, query(client, space, row))
        except ValueError as exc:
            print(pick, str(exc))
            continue
        results.append(result)
        print(json.dumps(result, indent=2))
    if results:
        path = Path("work") / datetime.now(timezone.utc).strftime(
            "ax-check-%Y%m%dT%H%M%SZ.json"
        )
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(results, indent=2))
        print("Saved", path)
    if len(results) != 2 or not all(r["transfer_verified"] for r in results):
        raise SystemExit(
            "Incomplete AX verification. Check the trace date, project, retention and Transfer evaluation."
        )


if __name__ == "__main__":
    main()
