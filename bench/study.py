import json
import os
import time
import uuid
from pathlib import Path
from . import model, observe
from .data import W, MAN, digest, save
from .media import decode


def folder():
    # Budget-only fixes must not invalidate paid model decisions.
    src = Path(model.__file__).read_bytes()
    identity = digest(
        MAN.read_bytes()
        + model.VERSION.encode()
        + src[: src.index(b"def charge(")]
        + src[src.index(b"class Budget(") :]
        + Path(__file__).with_name("media.py").read_bytes()
    )
    # Previously started studies retain their Phoenix dataset names.
    root = W / "runs"
    for marker in root.glob("*/decision.sha256"):
        if marker.read_text().strip() == identity:
            return marker.parent
    return root / identity[:16]


def load(path):
    return json.loads(path.read_text())


def result_path(c, policy):
    return folder() / f"{c['id']}_{policy}.json"


def reconcile_usage(row):
    """Replace worst-case input pricing only when the API identified every cache write."""
    for call in row["calls"]:
        usage = call.get("usage", {})
        detail = usage.get("input_tokens_details") or {}
        writes = detail.get("cache_write_tokens_details") or {}
        if "cache_write_tokens" not in detail or "cached_tokens" not in detail:
            continue
        if detail["cache_write_tokens"] != writes.get("ttl_12h_tokens", 0) + writes.get(
            "ttl_30m_tokens", 0
        ):
            continue
        if (
            not 0
            <= detail["cached_tokens"] + detail["cache_write_tokens"]
            <= usage["input_tokens"]
        ):
            continue
        model.charge(call["key"], model.cost(usage))


def once(c, policy, provider):
    path = result_path(c, policy)
    if path.exists():
        previous = load(path)
        if not previous.get("error") or not os.getenv("RETRY_ERRORS"):
            return previous
        save(folder() / "attempts" / (previous["run_id"] + ".json"), previous)
    n = None
    if policy == "matched":
        adaptive = load(result_path(c, "adaptive"))
        n = adaptive["count"]
    row = dict(
        clip_id=c["id"],
        policy=policy,
        run_id=uuid.uuid4().hex,
        split=c["split"],
        repetition=1,
        version=model.VERSION,
        model=model.CONFIG["model"],
        duration=c["meta"]["duration_seconds"],
        calls=[],
        reads=[],
        error=None,
        started=time.time(),
    )
    span = observe.spans(provider, row)
    with span("transfer.decision", "CHAIN") as log:
        start = time.monotonic()
        try:
            if policy == "matched" and (adaptive["error"] or not n):
                raise ValueError("No adaptive match")
            video = decode(W / (c["id"] + ".mp4"))
            if video[1] != c["pts"]:
                raise ValueError("PTS drift")
            row["prediction"] = model.run(video, row, n, span)
            row["scores"] = model.score(c["ref"], row["prediction"], row["duration"])
        except Exception as e:
            row["error"] = type(e).__name__
            if isinstance(e, model.Budget):
                save(folder() / "attempts" / (row["run_id"] + ".json"), row)
                raise
        times = [t for r in row["reads"] for t in r["times"]]
        row.update(
            seconds=time.monotonic() - start,
            count=len(times),
            repeated=len(times) - len(set(times)),
            tokens=sum(
                a["usage"]["input_tokens"] for a in row["calls"] if "usage" in a
            ),
            usd=sum(a.get("usd", 0) for a in row["calls"]),
        )
        onset = c["ref"]["onset"]
        attrs = dict(
            split=c["split"],
            truth=c["ref"]["label"],
            delivered=len(times),
            error=row["error"],
            **row.get("scores", {}),
        )
        if onset is not None:
            attrs.update(
                onset=onset, near_onset=any(abs(t - onset) <= 0.5 for t in times)
            )
        log({**attrs, "output.value": row.get("prediction"), "input.value": c["id"]})
        save(path, row)
        reconcile_usage(row)
    return row


def phoenix_evaluators():
    # Phoenix derives list entries from __qualname__, shared by all these closures.
    def completed(output):
        return output is not None and output["error"] is None

    def evaluator(key):
        def evaluate(output, expected):
            if output is None or output["error"]:
                return "failed"
            if (key == "caught" and expected["label"] == "normal") or (
                key == "false_alarm" and expected["label"] != "normal"
            ):
                return "ineligible"
            val = model.score(expected, output["prediction"], output["duration"])[key]
            return "ineligible" if val is None else bool(val)

        return evaluate

    keys = ("caught", "correct", "false_alarm", "abstain", "localized")
    return {"completed": completed, **{k: evaluator(k) for k in keys}}


def cached_smoke(clip):
    path = result_path(clip, "adaptive")
    if not path.exists():
        return False
    row = load(path)
    return not row["error"] and bool(row["count"])


def repair_smoke(px, ds, row, evaluators):
    """Keep the original experiment and its trace when only scores are missing."""
    for item in px.experiments.list(dataset_id=ds.id):
        if item["name"] != "smoke-adaptive":
            continue
        ran = px.experiments.get_experiment(experiment_id=item["id"])
        tasks = ran["task_runs"]
        if (
            len(tasks) != 1
            or (tasks[0].get("output") or {}).get("run_id") != row["run_id"]
        ):
            continue
        valid = {
            e.name
            for e in ran["evaluation_runs"]
            if not e.error and e.result is not None
        }
        missing = {k: v for k, v in evaluators.items() if k not in valid}
        if missing:
            print(
                "Reusing original model verdict and adding Phoenix scores",
                sorted(missing),
            )
            ran = px.experiments.evaluate_experiment(
                experiment=ran, evaluators=missing, retries=0
            )
        return ran
    return None


def validate_experiment(ran, lookup, evaluators):
    tasks = ran["task_runs"]
    ids = {(t.get("output") or {}).get("clip_id") for t in tasks if not t.get("error")}
    if len(tasks) != len(lookup) or ids != set(lookup):
        raise RuntimeError("Missing Phoenix task outputs")
    # Older attempts may also have a legacy annotation named 'evaluate'.
    successful = {
        (e.experiment_run_id, e.name)
        for e in ran["evaluation_runs"]
        if not e.error and e.result is not None
    }
    missing = [
        (t["id"], key)
        for t in tasks
        for key in evaluators
        if (t["id"], key) not in successful
    ]
    if missing:
        raise RuntimeError(f"Missing Phoenix evaluations: {missing}")


def experiment(px, provider, clips, phase, policy):
    name = f"armbench-{folder().name}-{phase}"
    marker = folder() / (phase + "-" + policy + ".done")
    if marker.exists():
        if not os.getenv("RETRY_ERRORS") or not any(
            load(result_path(c, policy))["error"] for c in clips
        ):
            return
        if (folder() / "protocol.json").exists() and phase != "test":
            raise RuntimeError("Development is frozen")
        (folder() / (phase + ".ax")).unlink(missing_ok=True)
    try:
        ds = px.datasets.get_dataset(dataset={"name": name})
    except ValueError:
        ds = px.datasets.create_dataset(
            name=name,
            inputs=[dict(clip_id=c["id"]) for c in clips],
            outputs=[c["ref"] for c in clips],
        )
    lookup = {c["id"]: c for c in clips}
    errors = []

    def task(input):
        if errors:
            return dict(clip_id=input["clip_id"], error="paused")
        try:
            r = once(lookup[input["clip_id"]], policy, provider)
            if phase == "smoke" and (r["error"] or not r["count"]):
                raise RuntimeError("Smoke failed. Inspect result JSON.")
            return {k: v for k, v in r.items() if k not in ("calls", "reads", "scores")}
        except Exception as e:
            errors.append(e)
            if isinstance(e, model.Budget):
                return dict(clip_id=input["clip_id"], error="budget")
            raise

    evaluators = phoenix_evaluators()
    ran = None
    if phase == "smoke" and cached_smoke(clips[0]):
        ran = repair_smoke(px, ds, load(result_path(clips[0], policy)), evaluators)
    if ran is None:
        ran = px.experiments.run_experiment(
            dataset=ds,
            task=task,
            experiment_name=phase + "-" + policy,
            evaluators=evaluators,
            retries=0,
            timeout=120,
        )
    provider.force_flush()
    if errors:
        raise errors[0]
    validate_experiment(ran, lookup, evaluators)
    save(
        marker,
        {k: ran[k] for k in ("experiment_id", "dataset_id", "dataset_version_id")},
    )


def protocol(dev, test, policies):
    frozen = folder() / "protocol.json"
    rows = [load(result_path(c, p)) for c in dev for p in policies]
    # Only add a terminal view if a 1 fps miss was caught with the final frame.
    recoveries = [
        c["id"]
        for c in dev
        if load(result_path(c, "1fps")).get("scores", {}).get("miss")
        and load(result_path(c, "last")).get("scores", {}).get("caught")
    ]
    extra = ["1fps+last"] if recoveries else []
    if extra and not all(result_path(c, extra[0]).exists() for c in dev):
        return extra
    rows.extend(load(result_path(c, p)) for c in dev for p in extra)
    for policy in policies + extra:
        if not any(r["policy"] == policy and not r["error"] for r in rows):
            raise RuntimeError(
                f"No successful development decisions for {policy}. Fix the error and resume with RETRY_ERRORS=1 before freezing."
            )
    proj = {
        k: sum(r[k] for r in rows) * len(test) / len(dev) for k in ["seconds", "usd"]
    }
    spec = dict(
        policies=policies + extra,
        recoveries=recoveries,
        estimate=proj,
        development_errors=sum(bool(r["error"]) for r in rows),
        onset_tolerance=0.5,
        config=model.CONFIG,
        prompt=model.PROMPT,
    )
    if frozen.exists() and load(frozen) != spec:
        raise RuntimeError("Frozen design differs")
    save(frozen, spec)
    print(
        "Held-out projection from development",
        proj,
        "errors",
        spec["development_errors"],
        "terminal recoveries",
        recoveries,
    )
    return extra


def smoke_projection(row, clips, policy_count):
    """Model each one-shot request at average smoke turn cost, including smoke once."""
    turns = len(row["calls"])
    if row["error"] or not turns or not all(c.get("usage") for c in row["calls"]):
        raise ValueError("Smoke usage incomplete")
    calls = clips * (turns + policy_count - 1)
    return dict(
        decisions=clips * policy_count,
        estimated_requests=calls,
        estimated_total_usd=round(row["usd"] * calls / turns, 6),
        optional_terminal_requests=clips,
        optional_terminal_usd=round(row["usd"] * clips / turns, 6),
    )


def require_smoke():
    if not MAN.exists():
        raise SystemExit("Run ./Smoke.command first.")
    root = folder()
    if not all(
        (root / name).exists()
        for name in ("smoke-adaptive.done", "verified.json", "smoke.ax")
    ):
        raise SystemExit("Run ./Smoke.command first to verify Phoenix and AX.")
    clip = next(c for c in load(MAN)["clips"] if c["split"] == "train")
    receipt = load(root / "verified.json")
    if (
        not cached_smoke(clip)
        or load(result_path(clip, "adaptive"))["run_id"] != receipt["run_id"]
    ):
        raise SystemExit("Smoke verdict and AX receipt do not match.")
    print("Verified smoke run", receipt["run_id"])


def check_projection(dev, test, policies):
    # Estimate remaining decisions by policy. Count existing spend only once.
    ledger = load(model.LEDGER)
    remaining = 0
    for p in policies:
        done = [load(result_path(c, p)) for c in dev]
        ok = [r for r in done if not r["error"]]
        if not ok:
            raise RuntimeError(
                f"No successful development rows for {p}. Check the development report."
            )
        pending = sum(not result_path(c, p).exists() for c in test)
        remaining += pending * sum(r["usd"] for r in ok) / len(ok)
    cap = float(os.getenv("CAP_USD", "60"))
    print(
        f"Estimated remaining test cost ${remaining:.2f}. Ledger ${sum(ledger.values()):.2f}. Cap ${cap:.2f}."
    )
    if sum(ledger.values()) + remaining > cap:
        raise model.Budget(
            "Projected remaining cost exceeds budget. Held-out run paused."
        )


def study(manifest, phase):
    dev = [c for c in manifest["clips"] if c["split"] == "train"]
    if (phase != "smoke" or not cached_smoke(dev[0])) and not os.getenv(
        "OPENAI_API_KEY"
    ):
        raise SystemExit("Missing OPENAI_API_KEY")
    for key in ("ARIZE_SPACE_ID", "ARIZE_API_KEY"):
        if not os.getenv(key):
            raise SystemExit("Missing " + key)
    test = [c for c in manifest["clips"] if c["split"] == "test"]
    px, provider = observe.connect()
    experiment(px, provider, dev[:1], "smoke", "adaptive")
    verified = folder() / "verified.json"
    if not verified.exists():
        r = load(result_path(dev[0], "adaptive"))
        from .ax import confirm

        px_id = load(folder() / "smoke-adaptive.done")["experiment_id"]
        project_id = confirm(px, r, px_id)
        save(
            verified,
            dict(
                project_id=project_id,
                trace_id=r["trace_id"],
                run_id=r["run_id"],
                verified=time.time(),
            ),
        )
    publish(dev[:1], ["adaptive"], "smoke")
    rates = sorted({1.0, *(float(x) for x in os.getenv("FPS", "0.5,1,2").split(","))})
    if not all(0 < x <= 60 for x in rates):
        raise ValueError("FPS")
    policies = ["adaptive", "last"] + [f"{x:g}fps" for x in rates] + ["matched"]
    if phase == "smoke":
        row = load(result_path(dev[0], "adaptive"))
        summary = {
            k: row[k]
            for k in (
                "clip_id",
                "run_id",
                "trace_id",
                "prediction",
                "scores",
                "usd",
                "count",
            )
        }
        summary.update(
            reference=dev[0]["ref"],
            usage=[c["usage"] for c in row["calls"]],
            phoenix=load(folder() / "smoke-adaptive.done"),
            projection=smoke_projection(row, len(dev) + len(test), len(policies)),
        )
        save(folder() / "smoke-summary.txt", summary)
        print(json.dumps(summary, indent=2))
        return
    existing = folder() / "protocol.json"
    if (
        existing.exists()
        and [p for p in load(existing)["policies"] if p != "1fps+last"] != policies
    ):
        raise RuntimeError("Restore frozen FPS")
    for p in policies:
        experiment(px, provider, dev, "development", p)
    for c in dev:
        for p in policies:
            r = load(result_path(c, p))
            if r["error"] or not r.get("scores", {}).get("correct"):
                print(
                    "Development review",
                    c["id"],
                    p,
                    "reference",
                    c["ref"]["label"],
                    r["error"] or r["prediction"],
                )
    extra = protocol(dev, test, policies)
    if extra:
        experiment(px, provider, dev, "development", extra[0])
        protocol(dev, test, policies)
    publish(dev, policies + extra, "development")
    if phase == "full":
        if not test:
            raise SystemExit("No official test clips in prefix")
        check_projection(dev, test, policies + extra)
        for p in policies + extra:
            experiment(px, provider, test, "test", p)
        publish(test, policies + extra, "test")


def publish(clips, policies, phase):
    marker = folder() / (phase + ".ax")
    if not marker.exists():
        observe.annotate([load(result_path(c, p)) for c in clips for p in policies])
        marker.touch()
