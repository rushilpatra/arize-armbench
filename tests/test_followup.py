import json
from types import SimpleNamespace as NS
from pathlib import Path

import pytest
from bench.check_ax import PICKS, check
from bench.explore import replay

ROWS = {
    (r["clip_id"], r["policy"]): r
    for r in map(json.loads, Path("results/decisions.jsonl").read_text().splitlines())
}


def test_cap_counts_the_turn_requesting_the_third_read():
    a, b = ROWS[PICKS[1], "adaptive"], ROWS[PICKS[1], "2fps"]
    out, calls, reads = replay(a, b)
    assert out is b and len(calls) == 5 and len(reads) == 4
    assert calls == a["calls"][:4] + b["calls"]
    assert reads == a["reads"][:3] + b["reads"]
    with pytest.raises(ValueError):
        replay(a, ROWS[PICKS[0], "2fps"])


def test_two_reads_without_fallback():
    a = ROWS[PICKS[0], "adaptive"]
    assert replay(a, ROWS[PICKS[0], "2fps"]) == (a, a["calls"], a["reads"])


@pytest.mark.parametrize("pick", PICKS)
def test_local_trace_parser_requires_native_evaluation_separately(pick):
    # Exercise field matching using local Phoenix data only.
    row = ROWS[pick, "adaptive"]
    traces = json.loads(Path("results/trace-examples.json").read_text())["phoenix_traces"]
    trace = next(t for t in traces if t["trace_id"] == row["trace_id"])
    spans = [
        NS(
            name=s["name"],
            context=NS(span_id=s["span_id"], trace_id=trace["trace_id"]),
            attributes=s["attributes"],
            evaluations=[],
        )
        for s in trace["spans"]
    ]
    result = check(row, spans)
    assert result["reads_verified"] and not result["transfer_verified"]
    tool = next(s for s in spans if s.name == "video_read_call")
    tool.attributes["count"] += 1
    with pytest.raises(ValueError, match="timestamps"):
        check(row, spans)
