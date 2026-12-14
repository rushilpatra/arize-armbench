"""Guard the examples a reader sees before running the benchmark."""
import csv
import json
import re
from pathlib import Path

README = Path("README.md").read_text()
CODE = re.findall(r"```python\n(.*?)```", README, re.S)
RUNS = [json.loads(line) for line in Path("results/decisions.jsonl").read_text().splitlines()]


def test_offline_examples():
    # Only execute the two local snippets. Never run the live request loop.
    scope = {}
    for prefix in ("from pathlib import Path", "import json", "# Continue the local example"):
        exec(next(c for c in CODE if c.startswith(prefix)), scope)
    pick = scope["agent"]["clip_id"]
    runs = {r["policy"]: r for r in RUNS if r["clip_id"] == pick}
    assert scope["record"]["times"] == runs["2fps"]["reads"][0]["times"]
    assert scope["matched"] == runs["matched"]["reads"][0]["indices"]
    assert scope["n"] == 49
    assert len(scope["steps"]) == 15
    assert scope["reads"][-1]["times"] == scope["agent"]["reads"][-1]["times"]
    prediction = runs["2fps"]["prediction"]
    assert prediction["label"] == "normal" and prediction["time"] is None
    assert prediction["description"] in README


def test_readme_scores():
    scope = {}
    exec(next(c for c in CODE if c.startswith("def detection_and_timing")), scope)
    refs = {c["id"]: c["ref"] for c in json.loads(Path("manifest.json").read_text())["clips"]}
    for run in RUNS:
        if run["split"] != "test":
            continue
        ref = refs[run["clip_id"]]
        caught, timed = scope["detection_and_timing"](ref, run)
        assert caught == (None if ref["label"] == "normal" else run["scores"]["caught"])
        assert timed == run["scores"]["localized"]
    with open("results/test-outcomes.csv") as f:
        for row in csv.DictReader(f):
            assert (f"| {row['Caught']} | {row['Onset']} | {row['Frames']} | "
                    f"{row['p50 s']} s | ${float(row['USD*']):.2f} |") in README


def test_trace_walkthrough():
    traces = json.loads(Path("results/trace-examples.json").read_text())["phoenix_traces"]
    agent = next(r for r in RUNS if r["clip_id"] == "007067001654260802596"
                 and r["policy"] == "adaptive")
    spans = next(t["spans"] for t in traces if t["trace_id"] == agent["trace_id"])
    reads = [s["attributes"] for s in spans if s["name"] == "video_read_call"]
    assert len(reads) == 6
    assert sum(s["name"] == "responses.create" for s in spans) == 8
    lines = [line for line in README.splitlines() if "→ video_read_call" in line]
    assert len(lines) == len(reads)
    for span, line in zip(reads, lines):
        q = span["request"]
        interval = f"{q['start_seconds']:.2f}–{q['end_seconds']:.2f} s"
        expected = f"{interval} {q['frames']['fps']:g} fps {span['count']} images"
        assert expected in " ".join(line.split())
