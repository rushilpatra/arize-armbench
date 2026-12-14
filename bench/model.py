import json
import os
import time
import math
import uuid
import requests
from .data import W, save, digest, LABELS
from .media import indices, deliver

PROMPT = """Inspect the warehouse transfer. Is a defect visible? Choose normal for an intact transfer, open for packaging opening, deconstruction for the item separating into parts, or insufficient if the evidence is unclear. For a defect cite the earliest clear visible evidence in seconds from the start, otherwise return null. Briefly describe what a reviewer can see at that instant. Use only the supplied visuals."""
CONFIG = dict(
    model="gpt-6.3-astra",
    reasoning={"effort": "medium"},
    store=False,
    include=["reasoning.encrypted_content"],
    max_output_tokens=3000,
    service_tier="default",
    text={
        "format": dict(
            type="json_schema",
            name="decision",
            strict=True,
            schema=dict(
                type="object",
                additionalProperties=False,
                required=["label", "time", "description"],
                properties=dict(
                    label=dict(type="string", enum=LABELS + ["insufficient"]),
                    time=dict(type=["number", "null"]),
                    description=dict(type="string"),
                ),
            ),
        )
    },
)
VERSION = digest(json.dumps([PROMPT, CONFIG], sort_keys=True).encode())[:12]
DEFECTS = LABELS[1:]
LEDGER = W / "spend.json"


def cost(u, upper=False):
    i = u["input_tokens"]
    detail = u.get("input_tokens_details") or {}
    cached = detail.get("cached_tokens", 0)
    written = detail.get("cache_write_tokens", detail.get("cache_creation_tokens", 0))
    factor = 2 if i > 272000 else 1
    base = i * 20 if upper else (i - cached - written) * 8 + cached * 0.4 + written * 10
    writes = detail.get("cache_write_tokens_details") or {}
    if not upper:
        base += 10 * writes.get("ttl_12h_tokens", 0)
    return (base * factor + u["output_tokens"] * (60 if factor == 2 else 40)) / 1e6


def charge(key, amount=None):
    ledger = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    if amount is None:
        cap = float(os.getenv("CAP_USD", "60"))
        # The request has no explicit breakpoints. Default 30m cache writes
        # are at most $20/M even in long context. Reserve the entire window.
        ttl = (CONFIG.get("prompt_cache_options") or {}).get("ttl", "30m")
        input_rate = 20 if ttl == "30m" else 40
        amount = (1_050_000 * input_rate + CONFIG["max_output_tokens"] * 60) / 1e6
        if not math.isfinite(cap) or sum(ledger.values()) + amount > cap:
            raise Budget(
                f"Request paused: ledger ${sum(ledger.values()):.4f} + "
                f"${amount:.2f} reserve exceeds the ${cap:.2f} cap."
            )
    ledger[key] = amount
    save(LEDGER, ledger)


class Budget(Exception):
    pass


def sample(video, policy, n):
    meta, pts, _ = video
    end = meta["duration_seconds"]
    if policy == "last":
        return [len(pts) - 1]
    if policy == "matched":
        return indices(pts, 0, end, n=n)
    rate = float(policy.split("+")[0].removesuffix("fps"))
    chosen = indices(pts, 0, end, fps=rate)
    if policy.endswith("+last") and chosen[-1] != len(pts) - 1:
        chosen.append(len(pts) - 1)
    return chosen


def initial(adaptive, frames):
    content = [dict(type="input_text", text=PROMPT)]
    if adaptive:
        content.append(
            dict(type="input_video_reference", execution="client", video_id="source")
        )
    else:
        for f in frames:
            content.extend(
                [
                    dict(type="input_text", text=f"{f['timestamp_seconds']:.6f} s"),
                    dict(type="input_image", image_url=f["image_url"]),
                ]
            )
    return [dict(role="user", content=content)]


def score(ref, p, duration=math.inf):
    defect = ref["label"] in DEFECTS
    alarm = p["label"] in DEFECTS
    abstain = p["label"] == "insufficient"
    onset = ref["onset"]
    err = (
        abs(p["time"] - onset)
        if alarm
        and p["time"] is not None
        and 0 <= p["time"] < duration
        and onset is not None
        else None
    )
    return dict(
        caught=defect and alarm,
        miss=defect and not alarm,
        false_alarm=not defect and alarm,
        abstain=abstain,
        correct=p["label"] == ref["label"],
        subtype=defect and p["label"] == ref["label"],
        onset_error=err,
        localized=(err is not None and err <= 0.5)
        if defect and onset is not None
        else None,
    )


def run(video, row, n, span):
    adaptive = row["policy"] == "adaptive"
    history = []

    def read(call, chosen=None):
        with span(call["type"], "TOOL") as log:
            start = time.monotonic()
            reply, record = deliver(video, call, chosen)
            record["seconds"] = time.monotonic() - start
            log(record)
            row["reads"].append(record)
            return reply

    frames = []
    if not adaptive:
        chosen = sample(video, row["policy"], n)
        frames = read(
            dict(type="sample", call_id="fixed", policy=row["policy"]), chosen
        )["output"]["frames"]
    history = initial(adaptive, frames)
    for turn in range(12):
        body = dict(CONFIG, input=history)
        if adaptive:
            body["tools"] = [dict(type="video_read", execution="client")]
        payload = json.dumps(body).encode()
        if len(payload) > 190 * 1024**2:
            raise ValueError("Replay size limit")
        with span("responses.create", "LLM") as log:
            key = uuid.uuid4().hex
            charge(key)
            start = time.monotonic()
            call = dict(turn=turn, key=key, sha256=digest(payload), bytes=len(payload))
            row["calls"].append(call)
            response = requests.post(
                "https://api.openai.com/v1/responses",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
                },
                timeout=180,
            )
            call.update(
                seconds=time.monotonic() - start,
                status=response.status_code,
                request_id=response.headers.get("x-request-id"),
            )
            if not response.ok:
                try:
                    err = response.json().get("error", {})
                    call.update(
                        api_error_type=err.get("type"),
                        api_error_code=err.get("code"),
                        parameter=err.get("param"),
                    )
                except (AttributeError, ValueError):
                    pass
                if response.status_code in [400, 401, 403, 404, 429]:
                    charge(key, 0)
                log(call)
                response.raise_for_status()
            result = response.json()
            u = result["usage"]
            charge(key, cost(u, True))
            call.update(
                usage=u, usd=cost(u), response_id=result["id"], model=result["model"]
            )
            log(
                {
                    **call,
                    "llm.model_name": result["model"],
                    "llm.token_count.prompt": u["input_tokens"],
                    "llm.token_count.completion": u["output_tokens"],
                }
            )
        if result["status"] != "completed":
            raise ValueError("Incomplete response")
        output = result["output"]
        calls = [
            c for c in output if c["type"] in ("video_read_call", "video_metadata_call")
        ]
        if not calls:
            p = json.loads(
                next(
                    part["text"]
                    for item in output
                    if item["type"] == "message"
                    for part in item["content"]
                    if part["type"] == "output_text"
                )
            )
            if p["label"] not in LABELS + ["insufficient"] or (
                p["time"] is not None and not math.isfinite(p["time"])
            ):
                raise ValueError("Invalid decision")
            return p
        history.extend(output)
        for c in calls:
            if c["video_id"] != "source" or c.get("status", "completed") != "completed":
                raise ValueError("Unexpected read")
            history.append(read(c))
    raise ValueError("Turn limit")
