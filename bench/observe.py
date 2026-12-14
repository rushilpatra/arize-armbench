import os
import json
from contextlib import contextmanager

PROJECT = "armbench-second-look"
PX = "http://localhost:6006"


def connect():
    from .ax import AXExporter, RESOURCE
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from phoenix.client import Client

    provider = TracerProvider(resource=RESOURCE)
    provider.add_span_processor(
        BatchSpanProcessor(OTLPSpanExporter(endpoint=PX + "/v1/traces"))
    )
    provider.add_span_processor(
        BatchSpanProcessor(
            AXExporter(
                space_id=os.environ["ARIZE_SPACE_ID"],
                api_key=os.environ["ARIZE_API_KEY"],
            )
        )
    )
    return Client(base_url=PX), provider


def spans(provider, row):
    @contextmanager
    def start(name, kind):
        with provider.get_tracer("armbench").start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        ) as s:

            def log(fields):
                for k, v in fields.items():
                    if v is not None:
                        s.set_attribute(
                            k, json.dumps(v) if isinstance(v, (dict, list)) else v
                        )

            log(
                dict(
                    run_id=row["run_id"],
                    clip_id=row["clip_id"],
                    policy=row["policy"],
                    **{"openinference.span.kind": kind},
                )
            )
            if kind == "CHAIN":
                row.update(
                    trace_id=format(s.get_span_context().trace_id, "032x"),
                    span_id=format(s.get_span_context().span_id, "016x"),
                )
            try:
                yield log
            except Exception:
                from opentelemetry.trace import StatusCode

                s.set_status(StatusCode.ERROR)
                raise

    return start


def annotate(rows):
    """Publish a native AX binary decision evaluation, separate from span attributes."""
    from arize import ArizeClient
    import pandas as pd

    records = []
    for r in rows:
        if r["error"]:
            continue
        s = r["scores"]
        label = (
            "miss"
            if s["miss"]
            else "falsealarm"
            if s["false_alarm"]
            else "abstain"
            if s["abstain"]
            else "caught"
            if s["caught"]
            else "clear"
        )
        records.append(
            {
                "context.span_id": r["span_id"],
                "eval.Transfer.label": label,
                "eval.Transfer.score": float(label in ("caught", "clear")),
                "eval.Transfer.explanation": "Binary decision. Abstaining on a defect counts as a miss.",
            }
        )
    if records:
        response = ArizeClient(
            api_key=os.environ["ARIZE_API_KEY"]
        ).spans.update_evaluations(
            space_id=os.environ["ARIZE_SPACE_ID"],
            project_name=PROJECT,
            dataframe=pd.DataFrame(records),
            force_http=True,
        )
        if hasattr(response, "raise_for_status"):
            response.raise_for_status()


def decoded(value):
    """AX can return OTLP JSON attributes as text or already decoded."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            pass
    return value


def attributes(span):
    # Avoid Span.to_json(), which fails on datetime fields in arize 8.70.
    attrs = span.attributes or {}
    meta = decoded(attrs.get("metadata"))
    return {**meta, **attrs} if isinstance(meta, dict) else attrs


def same_run(span, row):
    return bool(
        span.context
        and span.context.trace_id == row["trace_id"]
        and attributes(span).get("run_id") == row["run_id"]
    )


def matches(span, row):
    return same_run(span, row) and span.context.span_id == row["span_id"]


def misses(manifest):
    """Join AX's native eval query to this study, avoiding other experiments."""
    from arize import ArizeClient
    from .study import folder, load
    from collections import Counter

    client = ArizeClient(api_key=os.environ["ARIZE_API_KEY"])
    page = client.spans.list(
        project=PROJECT,
        space=os.environ["ARIZE_SPACE_ID"],
        filter="eval.Transfer.label = 'miss'",
        limit=1000,
    )
    refs = {c["id"]: c["ref"] for c in manifest["clips"]}
    counts = Counter()
    for path in folder().glob("*_*.json"):
        row = load(path)
        if row["split"] != "test" or not any(matches(s, row) for s in page.spans or []):
            continue
        ref = refs[row["clip_id"]]
        counts[row["policy"], ref["label"]] += 1
        times = [t for read in row["reads"] for t in read["times"]]
        print(
            row["policy"],
            ref["label"],
            row["clip_id"],
            row["trace_id"],
            "onset",
            ref["onset"],
            "delivered",
            times,
        )
    print("AX misses in latest 1000 matching spans over seven days", counts)
