"""All time coordinates are relative to the first displayed frame."""

import base64
import io
import json
import math
import subprocess
from bisect import bisect_left
from fractions import Fraction
from PIL import Image


def decode(path):
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_streams",
                "-show_frames",
                "-show_entries",
                "frame=best_effort_timestamp_time,duration_time",
                "-of",
                "json",
                str(path),
            ]
        )
    )
    if len(info["streams"]) != 1 or info["streams"][0]["codec_type"] != "video":
        raise ValueError("Only single silent video tracks supported")
    s = info["streams"][0]
    w, h = s["width"], s["height"]
    fps = float(Fraction(s["avg_frame_rate"]))
    frames = info["frames"]
    t = [float(f["best_effort_timestamp_time"]) for f in frames]
    pts = [round(x - t[0], 6) for x in t]
    if any(a >= b for a, b in zip(pts, pts[1:])):
        raise ValueError("Nonmonotonic PTS")
    duration = pts[-1] + (float(frames[-1].get("duration_time", 0)) or 1 / fps)
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-xerror",
            "-noautorotate",
            "-i",
            str(path),
            "-fps_mode",
            "passthrough",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    stride = w * h * 3
    if len(raw) != stride * len(t):
        raise ValueError("Frame count mismatch")
    return (
        dict(
            duration_seconds=duration,
            width=w,
            height=h,
            source_fps=fps,
            has_audio=False,
        ),
        pts,
        raw,
    )


def indices(pts, start, end, fps=None, n=None):
    """First PTS at/after each tick. Matched bins use nearest available PTS."""
    if not 0 <= start < end:
        raise ValueError()
    if n is not None:
        if not 1 <= n <= 500:
            raise ValueError()
        out = []
        for i in range(n):
            target = start + (i + 0.5) * (end - start) / n
            lo = out[-1] + 1 if out and n <= len(pts) else 0
            hi = len(pts) - n + i if n <= len(pts) else len(pts) - 1
            out.append(min(range(lo, hi + 1), key=lambda j: abs(pts[j] - target)))
        return out
    if not fps or fps <= 0 or (end - start) * fps > 500:
        raise ValueError()
    hits = []
    for i in range(math.ceil((end - start) * fps)):
        j = bisect_left(pts, round(start + i / fps, 6))
        if j < len(pts) and pts[j] < end and (not hits or hits[-1] != j):
            hits.append(j)
    return hits


def render(video, i, options):
    meta, pts, raw = video
    w, h = meta["width"], meta["height"]
    stride = w * h * 3
    im = Image.frombytes("RGB", (w, h), raw[i * stride : (i + 1) * stride])
    if c := options.get("crop"):
        x, y = c["x"], c["y"]
        r, b = x + c["width"], y + c["height"]
        if not (0 <= x < r <= w and 0 <= y < b <= h):
            raise ValueError()
        im = im.crop((x, y, r, b))
    if s := options.get("size"):
        if not all(0 < v <= 4096 for v in [s["width"], s["height"]]):
            raise ValueError()
        im = im.resize((s["width"], s["height"]), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return buf.getvalue(), im.size


def deliver(video, call, chosen=None):
    meta, pts, _ = video
    reply = dict(
        type=call["type"] + "_output", execution="client", call_id=call["call_id"]
    )
    log = dict(request=call, times=[], indices=[], count=0)
    if call["type"] == "video_metadata_call":
        return dict(reply, output=meta), dict(log, metadata=meta)
    reply["status"] = "completed"
    opts = call.get("frames") or {}
    try:
        if chosen is None:
            if "frames" not in call["modalities"]:
                raise ValueError()
            chosen = indices(
                pts,
                call["start_seconds"],
                min(meta["duration_seconds"], call["end_seconds"]),
                fps=opts["fps"],
            )
        if not chosen:
            raise ValueError()
        frames = []
        total = 0
        for i in chosen:
            jpg, size = render(video, i, opts)
            total += len(jpg)
            if total > 48 * 1024**2:
                raise ValueError()
            frames.append(
                dict(
                    timestamp_seconds=pts[i],
                    image_url="data:image/jpeg;base64,"
                    + base64.b64encode(jpg).decode(),
                )
            )
        log.update(
            times=[pts[i] for i in chosen],
            indices=chosen,
            size=list(size),
            count=len(chosen),
        )
        reply["output"] = {"frames": frames}
    except (ValueError, KeyError, TypeError):
        reply["output"] = (
            "Unavailable. Silent source. Try a shorter in-bounds frame read."
        )
        log["error"] = reply["output"]
    return reply, log
