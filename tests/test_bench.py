import contextlib
import gzip
import io
import json
import os
import subprocess
import tarfile
from unittest.mock import Mock
import pytest
from bench import data, media, model, study, report


@pytest.fixture
def video(tmp_path):
    file = tmp_path / "open_secret123.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=96x64:rate=4:duration=2",
            "-vf",
            "select=not(eq(n\\,2))",
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            str(file),
        ],
        check=True,
    )
    return media.decode(file)


def test_real_decoder_and_ticks(video):
    meta, pts, _ = video
    assert pts == [0, 0.25, 0.75, 1, 1.25, 1.5, 1.75]
    assert meta["duration_seconds"] == 2
    assert model.sample(video, "2fps", None) == [0, 2, 3, 5]
    assert model.sample(video, "0.5fps", None) == [0]
    assert model.sample(video, "1fps+last", None) == [0, 3, 6]
    assert model.sample(video, "last", None) == [6]


def test_matched(video):
    assert model.sample(video, "matched", 2) == [1, 5] or model.sample(
        video, "matched", 2
    ) == [2, 5]
    for n in range(1, 30):
        hits = model.sample(video, "matched", n)
        assert len(hits) == n and hits == sorted(hits)
        assert len(set(hits)) == min(n, len(video[1]))


def test_native_read(video):
    call = dict(
        type="video_read_call",
        call_id="x",
        start_seconds=0.25,
        end_seconds=1.25,
        modalities=["frames"],
        frames=dict(
            fps=4,
            crop=dict(x=2, y=3, width=48, height=50),
            size=dict(width=24, height=25),
        ),
        compression=0.05,
    )
    reply, r = media.deliver(video, call)
    assert r["times"] == [0.25, 0.75, 1] and r["size"] == [24, 25]
    assert "base64" not in json.dumps(r) and reply["call_id"] == "x"
    assert media.deliver(video, call)[1] == r
    assert isinstance(
        media.deliver(video, dict(call, modalities=["audio"]))[0]["output"], str
    )
    assert (
        media.deliver(video, dict(type="video_metadata_call", call_id="m"))[0]["output"]
        == video[0]
    )


def test_blinding_and_replay(video, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "secret123")
    row = dict(policy="adaptive", clip_id="secret123", reads=[], calls=[])
    # Protocol fixture stops before a verdict. No test observations are exported.
    call = dict(
        type="video_read_call",
        video_id="source",
        call_id="x",
        start_seconds=0,
        end_seconds=1,
        modalities=["frames"],
        frames=dict(fps=2),
        compression=0.05,
    )
    response = Mock(ok=True, status_code=200, headers={})
    response.json.return_value = dict(
        status="completed",
        usage=dict(input_tokens=1, output_tokens=1),
        id="r",
        model="fixture",
        output=[call],
    )
    post = Mock(side_effect=[response, InterruptedError()])
    monkeypatch.setattr(model.requests, "post", post)
    with pytest.raises(InterruptedError):
        model.run(video, row, None, lambda *_: contextlib.nullcontext(lambda _: None))
    body = json.loads(post.call_args.kwargs["data"])
    assert (
        body["input"][1] == call
        and body["input"][2]["type"] == "video_read_call_output"
    )
    assert "secret123" not in json.dumps(body)
    assert "base64" not in json.dumps(row)
    fixed = model.initial(False, body["input"][2]["output"]["frames"])
    assert fixed[0]["content"][0] == body["input"][0]["content"][0]
    assert "secret123" not in json.dumps(fixed)


def test_annotation():
    row = dict(label="Open ", annotations=[dict(label="Open ", frame_idx=1)])
    assert data.reference(row, [0, 0.3])["onset"] == 0.3
    assert data.reference(row, [0])["onset"] is None
    row["annotations"].append(dict(label="Deconstruction", frame_idx=0))
    assert data.reference(row, [0, 0.3])["flags"]


def test_metrics():
    refs = {
        "a": dict(label="open", onset=1),
        "b": dict(label="normal", onset=None),
        "c": dict(label="deconstruction", onset=None),
    }

    def fixture(k, p, y, t):
        return dict(
            clip_id=k,
            policy=p,
            scores=model.score(refs[k], dict(label=y, time=t)),
            seconds=1,
            usd=0,
            count=2,
            repeated=0,
            tokens=0,
            error=None,
        )

    rows = [
        fixture("a", "adaptive", "deconstruction", 1.5),
        fixture("b", "adaptive", "insufficient", None),
        fixture("a", "1fps", "insufficient", None),
        fixture("c", "1fps", "normal", None),
        dict(clip_id="c", policy="adaptive", error="timeout", usd=0),
    ]
    table, pairs = report.summary(rows, refs)
    assert table[1][1:8] == [1, "1/1", "1/1", "0/0", "0/1", "0/1", "1/1"]
    assert pairs[0][2:6] == [1, 1, 0, 1]
    assert rows[0]["scores"]["localized"] and rows[2]["scores"]["miss"]
    assert rows[3]["scores"]["localized"] is None


def test_resume(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data.save(data.MAN, {})
    c = {"id": "123"}
    data.save(study.result_path(c, "last"), {"saved": True})
    assert study.once(c, "last", None) == {"saved": True}
    monkeypatch.setenv("CAP_USD", "40")
    model.charge("request")
    with pytest.raises(model.Budget):
        model.charge("next")
    model.charge("request", 0.1)
    model.charge("next")


def test_prefix(tmp_path):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as t:
        for key, size in [("a", 4096), ("b", 65536)]:
            m = tarfile.TarInfo("videos/" + key + ".mp4")
            m.size = size
            t.addfile(m, io.BytesIO(os.urandom(size)))
    p = tmp_path / "prefix"
    p.write_bytes(gzip.compress(stream.getvalue())[:32768])
    assert [(k, len(v)) for k, v in data.members(p)] == [("a", 4096)]


def test_cost_and_window():
    u = dict(
        input_tokens=1000,
        output_tokens=10,
        input_tokens_details=dict(
            cached_tokens=200,
            cache_write_tokens=300,
            cache_write_tokens_details=dict(ttl_12h_tokens=100),
        ),
    )
    assert model.cost(u) == pytest.approx(
        (500 * 8 + 200 * 0.4 + 200 * 10 + 100 * 20 + 400) / 1e6
    )
    assert model.cost(u, True) >= model.cost(u)
    assert not model.score(
        dict(label="open", onset=0.1), dict(label="open", time=-0.1)
    )["localized"]


def test_human_review(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data.W.mkdir()
    (data.W / "reviewed.csv").write_text(
        "run,reviewer,visible_yes_no_unclear,description_helpful\na,X,yes,unclear\n"
    )
    rows = [
        dict(
            run_id=r,
            split="test",
            policy="last",
            prediction=dict(label="open"),
            error=None,
        )
        for r in "ab"
    ]
    assert report.reviewed(rows) == [["test", "last", 2, 1, 1, 0, 0, 1]]


def test_viewer_without_results(tmp_path, monkeypatch, video):
    monkeypatch.chdir(tmp_path)
    data.W.mkdir()
    manifest = dict(
        coverage={},
        clips=[
            dict(
                id="fixture",
                split="train",
                meta=video[0],
                ref=dict(label="normal", onset=None, flags=[]),
            )
        ],
    )
    data.save(data.MAN, manifest)
    report.report(manifest)
    html = (data.W / "index.html").read_text()
    assert "No complete held-out defect triples yet." in html
    import shutil

    if shutil.which("node"):
        subprocess.run(
            ["node", "--check"],
            input=html.split("<script>")[1].split("</script>")[0],
            text=True,
            check=True,
        )


def test_common_denominator():
    refs = {k: dict(label="open") for k in "abc"}
    rows = [
        dict(
            clip_id=k,
            policy=p,
            split="test",
            scores=dict(caught=hit),
            count=2,
            error=None,
        )
        for k, p, hit in [
            ("a", "adaptive", True),
            ("a", "1fps", False),
            ("a", "matched", True),
            ("b", "adaptive", True),
            ("b", "1fps", False),
        ]
    ]
    assert "1 shared test defects" in report.takeaway(rows, refs)
    assert "caught the same 1 of 1" in report.takeaway(rows, refs)
    assert "Partial matched comparison (1/3 clips)" in report.takeaway(rows, refs, 3)
    rows[2]["count"] = 1
    with pytest.raises(ValueError):
        report.takeaway(rows, refs)


def test_local_acquisition_join_and_restore(video, tmp_path, monkeypatch):
    """Generated source data tests the bounded acquisition path without HTTP."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PREFIX_MIB", "1")
    mock = Mock()
    mock.json.return_value = {"sha": "local-fixture"}
    monkeypatch.setattr(data.requests, "get", Mock(return_value=mock))
    root = data.W / "local-fixture"
    root.mkdir(parents=True)
    with (root / "video_annotations_104075.jsonl").open("w") as f:
        for s, n in [("train", 8757), ("test", 11251)]:
            keys = [f"{s}{i}" for i in range(n)]
            (root / (s + ".csv")).write_text("\n".join(keys))
            pq.write_table(
                pa.table(dict(pick_id=keys, label=["nominal"] * n)),
                root / (s + "-00000-of-00001.parquet"),
            )
            for k in keys:
                print(json.dumps(dict(id=k, label="nominal", annotations=[])), file=f)
    clip = (tmp_path / "open_secret123.mp4").read_bytes()
    with tarfile.open(
        root / "armbench-defects-video-0.1.tar.gz.1048576", "w:gz"
    ) as tar:
        for key in ["train1", "test1", "test2"]:
            # Make the second test member byte-distinct via a valid empty MP4 box.
            if key == "test2":
                clip += b"\x00\x00\x00\x08free"
            member = tarfile.TarInfo("videos/" + key + ".mp4")
            member.size = len(clip)
            tar.addfile(member, io.BytesIO(clip))
    m = data.acquire()
    assert m["coverage"] == {"test/normal": 2, "train/normal": 1}
    assert m["rejected"] == {"test1": "duplicate media"}
    assert [c["id"] for c in m["clips"]] == ["train1", "test2"]
    assert m["clips"][0]["pts"] == video[1]
    (data.W / "train1.mp4").write_bytes(b"corrupt")
    assert data.acquire() == m
    assert (data.W / "train1.mp4").read_bytes() == clip[:-8]


def test_smoke_projection_counts_smoke_once():
    row = dict(error=None, calls=[dict(usage={"input_tokens": 10})] * 3, usd=0.12)
    result = study.smoke_projection(row, 36, 6)
    assert result["decisions"] == 216
    assert result["estimated_requests"] == 288
    assert result["estimated_total_usd"] == pytest.approx(11.52)
    assert result["optional_terminal_requests"] == 36
    with pytest.raises(ValueError):
        study.smoke_projection(dict(row, calls=[]), 36, 6)


def test_armbench_missing_second_event_and_float_indices():
    events = [dict(label="Open ", frame_idx=1), dict(label="nan", frame_idx=None)]
    ref = data.reference(dict(label="open", annotations=events), [0, 0.25, 0.5])
    assert ref["onset"] == 0.25 and ref["flags"] == []
    events[1] = dict(label="Open ", frame_idx=2.0)
    ref = data.reference(dict(label="open", annotations=events), [0, 0.25, 0.5])
    assert ref["onset"] is None and ref["flags"] == ["multiple or missing"]
    events[1] = dict(label="Open ", frame_idx=2.5)
    assert (
        "invalid index"
        in data.reference(dict(label="open", annotations=events), [0, 0.25, 0.5])[
            "flags"
        ]
    )


def test_pre_onset_frame_is_not_post_onset_coverage():
    clip = dict(
        split="test",
        meta=dict(duration_seconds=2),
        pts=[0, 0.5, 1, 1.5],
        ref=dict(onset=0.2),
    )
    rows = report.timing_coverage([clip, dict(clip, split="train")])
    assert rows[2] == ["1fps", 1, 2, 1, 1, 0]
    assert rows[3] == ["2fps", 1, 4, 1, 1, 1]


def test_phoenix_distinct_scoring_names():
    sdk = pytest.importorskip("phoenix.client.resources.experiments")
    registered = sdk._evaluators_by_name(study.phoenix_evaluators())
    assert set(registered) == {
        "completed",
        "caught",
        "correct",
        "false_alarm",
        "abstain",
        "localized",
    }
    output = dict(prediction=dict(label="normal", time=None), duration=4, error=None)
    results = {
        name: ev.evaluate(output=output, expected=dict(label="normal", onset=None))
        for name, ev in registered.items()
    }
    assert results["correct"]["score"] == 1
    assert results["false_alarm"]["score"] == 0
    assert results["localized"]["label"] == "ineligible"


def test_repair_existing_smoke_without_new_task():
    from types import SimpleNamespace

    evaluators = study.phoenix_evaluators()

    def annotation(name):
        return SimpleNamespace(
            name=name, experiment_run_id="t", result={"label": "ok"}, error=None
        )

    row = dict(clip_id="pick", run_id="original")
    original = dict(
        task_runs=[dict(id="t", output=row)],
        evaluation_runs=[annotation("completed"), annotation("evaluate")],
    )
    with pytest.raises(RuntimeError, match="Missing Phoenix evaluations"):
        study.validate_experiment(original, {"pick"}, evaluators)
    px = Mock()
    px.experiments.list.return_value = [dict(name="smoke-adaptive", id="id")]
    px.experiments.get_experiment.return_value = original
    px.experiments.evaluate_experiment.side_effect = (
        lambda experiment, evaluators, retries: dict(
            experiment,
            evaluation_runs=experiment["evaluation_runs"]
            + [annotation(k) for k in evaluators],
        )
    )
    result = study.repair_smoke(px, SimpleNamespace(id="dataset"), row, evaluators)
    assert set(
        px.experiments.evaluate_experiment.call_args.kwargs["evaluators"]
    ) == set(evaluators) - {"completed"}
    study.validate_experiment(result, {"pick"}, evaluators)
    px.experiments.run_experiment.assert_not_called()


def test_ax_resource_isolated_from_phoenix():
    pytest.importorskip("arize.otel")
    from bench.ax import for_ax, PROJECT, PROJECT_NAME
    from phoenix.client.resources.experiments import capture_spans
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import ReadableSpan
    from opentelemetry.trace import SpanContext

    # Local SDK resource test, no exporter, network, or saved telemetry.
    with capture_spans(Resource({PROJECT_NAME: "experiment"})):
        original = ReadableSpan(
            "test",
            context=SpanContext(1, 2, False),
            resource=Resource({PROJECT_NAME: PROJECT}),
        )
        routed = for_ax(original)
    assert original.resource.attributes[PROJECT_NAME] == "experiment"
    assert routed.resource.attributes[PROJECT_NAME] == PROJECT
    assert original.context == routed.context


def test_ax_missing_project_resolution():
    pytest.importorskip("arize.otel")
    from bench.ax import resolve, PROJECT, NotFoundError

    client = Mock()
    client.projects.get.side_effect = NotFoundError("project", PROJECT)
    client.projects.create.return_value = Mock(space_id="space", id="resolved")
    client.projects.create.return_value.name = PROJECT
    assert resolve(client, "space") == "resolved"
    client.projects.create.assert_called_once_with(name=PROJECT, space="space")
    client.projects.get.side_effect = NotFoundError("space", "other")
    with pytest.raises(NotFoundError):
        resolve(client, "other")
    assert client.projects.create.call_count == 1


def test_ax_datetime_readback():
    pytest.importorskip("arize.otel")
    from arize._generated.api_client.models.span import Span
    from bench.ax import verified
    from bench.observe import matches

    # Exercise the installed parser locally. No network or telemetry writes.
    row = dict(
        trace_id="trace",
        span_id="decision",
        run_id="run",
        reads=[dict(request={"call_id": "a"}, count=2, times=[0, 0.5])],
    )

    def parse(name, span_id, **attrs):
        return Span.from_dict(
            dict(
                name=name,
                start_time="2026-12-13T09:15:20Z",
                end_time="2026-12-13T09:15:21Z",
                context=dict(trace_id="trace", span_id=span_id),
                attributes=dict(run_id="run", **attrs),
            )
        )

    root = parse("transfer.decision", "decision")
    read = parse(
        "video_read_call", "read", request='{"call_id":"a"}', count=2, times="[0,0.5]"
    )
    assert root.start_time.year == 2026
    assert matches(root, row) and not matches(read, row)
    assert verified([root, read], row)
    assert not verified([root], row)
    assert not verified([root, read], dict(row, run_id="other"))
    read.attributes.update(request={"call_id": "a"}, times=[0, 0.5])
    assert verified([root, read], row)
    read.attributes["times"] = [0, 0.75]
    assert not verified([root, read], row)


def test_reconcile_preserves_unreported_usage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data.save(model.LEDGER, {"a": 0.02, "b": 42.18})
    usage = dict(
        input_tokens=1000,
        output_tokens=10,
        input_tokens_details=dict(
            cached_tokens=200,
            cache_write_tokens=300,
            cache_write_tokens_details=dict(ttl_30m_tokens=300),
        ),
    )
    study.reconcile_usage(dict(calls=[dict(key="a", usage=usage), dict(key="b")]))
    assert study.load(model.LEDGER) == {"a": model.cost(usage), "b": 42.18}


def test_projection_skips_completed_and_respects_cap(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data.save(data.MAN, {})
    data.save(model.LEDGER, {"spent": 58.5})
    monkeypatch.setenv("CAP_USD", "60")
    dev = [dict(id="dev")]
    test = [dict(id="first"), dict(id="second")]
    data.save(study.result_path(dev[0], "last"), dict(error=None, usd=1))
    with pytest.raises(model.Budget):
        study.check_projection(dev, test, ["last"])
    data.save(study.result_path(test[0], "last"), dict(error=None, usd=1))
    study.check_projection(dev, test, ["last"])


def test_budget_resume_with_existing_spend(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CAP_USD", "60")
    model.charge("prior", 18.0744536)
    model.charge("next")
    assert study.load(model.LEDGER)["next"] == 21.18
    model.charge("next", 0.30)
    monkeypatch.setitem(model.CONFIG, "prompt_cache_options", {"ttl": "12h"})
    with pytest.raises(model.Budget, match="42.18 reserve"):
        model.charge("expensive")
    assert "expensive" not in study.load(model.LEDGER)


def test_skipped_phoenix_task():
    checks = study.phoenix_evaluators()
    assert checks.pop("completed")(None) is False
    for evaluate in checks.values():
        assert evaluate(None, {}) == "failed"


def test_cache_marker_requires_matching_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data.save(data.MAN, {"clips": []})
    previous = data.W / "runs" / "previous"
    previous.mkdir(parents=True)
    source = study.Path(model.__file__).read_bytes()
    identity = data.digest(
        data.MAN.read_bytes()
        + model.VERSION.encode()
        + source[: source.index(b"def charge(")]
        + source[source.index(b"class Budget(") :]
        + study.Path(media.__file__).read_bytes()
    )
    (previous / "decision.sha256").write_text(identity)
    assert study.folder() == previous
    data.save(data.MAN, {"clips": ["changed"]})
    assert study.folder() != previous
