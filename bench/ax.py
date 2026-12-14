"""Export original OpenTelemetry spans to a stable AX project."""

import os
import time
import json
from datetime import datetime, timezone, timedelta
from contextvars import Context
from arize import ArizeClient
from arize.otel import HTTPSpanExporter, PROJECT_NAME, ARIZE_PROJECT_TYPE_ATTR
from arize.utils.resolve import NotFoundError
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.trace import SpanContext, TraceFlags, Status, StatusCode

from .observe import PROJECT, attributes, decoded, matches, same_run

RESOURCE = Resource({PROJECT_NAME: PROJECT, ARIZE_PROJECT_TYPE_ATTR: "application"})


def for_ax(span):
    # Phoenix modifies resources in the experiment context. Copy only for AX,
    # outside that context, keeping the real IDs, parents, attributes and timing.
    return Context().run(
        ReadableSpan,
        name=span.name,
        context=span.context,
        parent=span.parent,
        resource=span.resource.merge(RESOURCE),
        attributes=span.attributes,
        events=span.events,
        links=span.links,
        kind=span.kind,
        status=span.status,
        start_time=span.start_time,
        end_time=span.end_time,
        instrumentation_scope=span.instrumentation_scope,
    )


class AXExporter(HTTPSpanExporter):
    def export(self, spans):
        return super().export([for_ax(s) for s in spans])


def resolve(client, space):
    try:
        project = client.projects.get(project=PROJECT, space=space)
    except NotFoundError as exc:
        if exc.resource_type != "project":
            raise
        print("Creating AX project", PROJECT)
        project = client.projects.create(name=PROJECT, space=space)
    if (
        not project.id
        or project.name != PROJECT
        or (project.space_id and project.space_id != space)
    ):
        raise RuntimeError("Check ARIZE_SPACE_ID and the AX project's space")
    return project.id


def flatten(values, prefix=""):
    for k, v in values.items():
        if isinstance(v, dict):
            yield from flatten(v, prefix + k + ".")
        elif v is not None:
            yield prefix + k, v


def restore(spans, row):
    """Recover the original workflow only. Never create spans from predictions."""

    def nanos(iso):
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp()) * 10**9 + dt.microsecond * 1000

    def context(sid):
        return SpanContext(int(row["trace_id"], 16), int(sid, 16), False, TraceFlags(1))

    found = []
    for s in spans:
        attrs = dict(flatten(s.get("attributes", {})))
        if (
            s["context"]["trace_id"] != row["trace_id"]
            or attrs.get("run_id") != row["run_id"]
        ):
            continue
        if (
            attrs.get("clip_id") != row["clip_id"]
            or attrs.get("policy") != row["policy"]
        ):
            continue
        if s["name"] not in {
            "transfer.decision",
            "responses.create",
            "video_metadata_call",
            "video_read_call",
        }:
            continue
        attrs["openinference.span.kind"] = s["span_kind"]
        if "base64," in json.dumps(attrs):
            raise ValueError("Unexpected payload in Phoenix trace")
        found.append(
            ReadableSpan(
                name=s["name"],
                context=context(s["context"]["span_id"]),
                parent=context(s["parent_id"]) if s.get("parent_id") else None,
                resource=RESOURCE,
                attributes=attrs,
                start_time=nanos(s["start_time"]),
                end_time=nanos(s["end_time"]),
                status=Status(StatusCode[s["status_code"].upper()]),
            )
        )
    if not any(
        s.name == "transfer.decision" and s.context.span_id == int(row["span_id"], 16)
        for s in found
    ) or len(found) != 1 + len(row["calls"]) + len(row["reads"]):
        raise RuntimeError(
            "Incomplete original Phoenix trace. Check the smoke experiment before retrying."
        )
    return found


def verified(spans, row):
    if not any(s.name == "transfer.decision" and matches(s, row) for s in spans):
        return False
    expected = {
        r["request"]["call_id"]: (r["count"], r["times"])
        for r in row["reads"]
        if r["count"]
    }
    if not expected:
        return False
    for span in spans:
        if span.name != "video_read_call" or not same_run(span, row):
            continue
        fields = attributes(span)
        request = decoded(fields.get("request"))
        call_id = (
            request.get("call_id")
            if isinstance(request, dict)
            else fields.get("request.call_id")
        )
        delivered = (decoded(fields.get("count")), decoded(fields.get("times")))
        if call_id in expected and delivered == expected[call_id]:
            del expected[call_id]
    return not expected


def confirm(px, row, experiment_id):
    space = os.environ["ARIZE_SPACE_ID"]
    client = ArizeClient(api_key=os.environ["ARIZE_API_KEY"])
    project_id = resolve(client, space)
    start = datetime.fromtimestamp(row["started"], timezone.utc) - timedelta(minutes=1)
    end = start + timedelta(seconds=row["seconds"] + 120)
    for attempt in range(16):
        page = client.spans.list(
            project=project_id, start_time=start, end_time=end, limit=100
        )
        if verified(page.spans or [], row):
            print("AX readback", PROJECT, row["trace_id"])
            return project_id
        if attempt == 2:
            experiment = px.experiments.get_experiment(experiment_id=experiment_id)
            source = px.spans.get_spans(
                project_identifier=experiment["project_name"],
                trace_ids=[row["trace_id"]],
            )
            original = restore(source, row)
            # Preserve existing AX spans if ingestion partially succeeded.
            present = {
                s.context.span_id
                for s in page.spans or []
                if s.context and s.context.trace_id == row["trace_id"]
            }
            missing = [
                s for s in original if format(s.context.span_id, "016x") not in present
            ]
            if missing:
                print(
                    "Forwarding",
                    len(missing),
                    "original Phoenix spans to AX over HTTPS",
                )
                exporter = AXExporter(
                    space_id=space, api_key=os.environ["ARIZE_API_KEY"]
                )
                try:
                    if exporter.export(missing) != SpanExportResult.SUCCESS:
                        raise RuntimeError(
                            "AX export failed. Check the project's write access and space ID."
                        )
                finally:
                    exporter.shutdown()
        time.sleep(4)
    raise RuntimeError(
        "AX did not return the decision and video reads. Check project access and ingestion in "
        + PROJECT
    )
