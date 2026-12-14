from pathlib import Path
import csv
import json
import statistics
from collections import Counter
from .data import W, LABELS
from .study import folder, load
from .media import decode, render


def summary(rows, refs):
    policies = sorted({r["policy"] for r in rows})
    table = []

    def ratio(items, key):
        return f"{sum(bool(r['scores'][key]) for r in items)}/{len(items)}"

    for policy in policies:
        all_runs = [r for r in rows if r["policy"] == policy]
        ok = [r for r in all_runs if not r["error"]]
        groups = [[r for r in ok if refs[r["clip_id"]]["label"] == y] for y in LABELS]
        normal, opened, parts = groups
        defects = opened + parts
        eligible = [r for r in defects if r["scores"]["localized"] is not None]
        table.append(
            [
                policy,
                len(all_runs) - len(ok),
                ratio(defects, "caught"),
                ratio(opened, "caught"),
                ratio(parts, "caught"),
                ratio(defects, "subtype"),
                ratio(normal, "false_alarm"),
                *[ratio(g, "abstain") for g in groups],
                ratio(eligible, "localized"),
                ratio([r for r in eligible if r["scores"]["caught"]], "localized"),
                round(statistics.median(r["seconds"] for r in ok), 2) if ok else None,
                sum(r["count"] for r in ok),
                sum(r["repeated"] for r in ok),
                sum(r["tokens"] for r in ok),
                round(sum(r["usd"] for r in all_runs), 5),
            ]
        )
    pairs = []
    valid = {(r["clip_id"], r["policy"]): r for r in rows if not r["error"]}
    for policy in policies:
        if policy == "adaptive":
            continue
        both = [
            (valid[k, "adaptive"], valid[k, policy])
            for k in refs
            if (k, "adaptive") in valid and (k, policy) in valid
        ]
        for metric in ("caught", "localized", "false_alarm", "subtype"):
            paired = [
                (a, b)
                for a, b in both
                if (refs[a["clip_id"]]["label"] == "normal")
                == (metric == "false_alarm")
                and a["scores"][metric] is not None
            ]
            wins = sum(
                a["scores"][metric] and not b["scores"][metric] for a, b in paired
            )
            losses = sum(
                b["scores"][metric] and not a["scores"][metric] for a, b in paired
            )
            pairs.append(
                [
                    policy,
                    metric,
                    len(paired),
                    wins,
                    losses,
                    wins - losses,
                    round(sum(a["usd"] - b["usd"] for a, b in paired), 5),
                ]
            )
    return table, pairs


def report(manifest):
    refs = {c["id"]: c["ref"] for c in manifest["clips"]}
    rows = [
        load(p)
        for p in sorted(folder().glob("*.json"))
        if p.name not in ("protocol.json", "verified.json")
    ]
    tables = []
    for split in ("test", "train"):
        data = [r for r in rows if r["split"] == split]
        table, pairs = summary(data, refs)
        for title, head, body in [
            (
                "outcomes",
                "Policy|Errors|Caught|Open|Parts|Subtype|False flags|Abstain N|A O|A D|Onset|Onset if caught|p50 s|Frames|Repeats|Input tok|USD*",
                table,
            ),
            (
                "paired",
                "Baseline|Metric|Pairs|Adaptive only|Baseline only|Net|Δ USD*",
                pairs,
            ),
        ]:
            tables.append([split + " · " + title, head.split("|"), body])
            with (W / (split + "-" + title + ".csv")).open("w") as f:
                csv.writer(f).writerows([head.split("|"), *body])
    timing = timing_coverage(manifest["clips"])
    if timing:
        headers = [
            "Policy",
            "Test clips",
            "Frames",
            "Eligible onsets",
            "Within ±0.5 s",
            "0 to +0.5 s",
        ]
        tables.append(["Sampling coverage before model inference", headers, timing])
        with (W / "timing-coverage.csv").open("w") as f:
            csv.writer(f).writerows([headers, *timing])
    with (W / "review-template.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "run",
                "pick",
                "policy",
                "truth",
                "onset",
                "flags",
                "decision",
                "seconds",
                "description",
                "delivered",
                "visible_yes_no_unclear",
                "description_helpful",
                "reason",
                "reviewer",
            ]
        )
        for r in rows:
            if r["error"]:
                continue
            p = r["prediction"]
            ref = refs[r["clip_id"]]
            writer.writerow(
                [
                    r["run_id"],
                    r["clip_id"],
                    r["policy"],
                    ref["label"],
                    ref["onset"],
                    ref["flags"],
                    p["label"],
                    p["time"],
                    "'" + p["description"],
                    [t for read in r["reads"] for t in read["times"]],
                    "",
                    "",
                    "",
                    "",
                ]
            )
    if reviews := reviewed(rows):
        tables.append(
            [
                "Human review",
                [
                    "Split",
                    "Policy",
                    "Flags",
                    "Reviewed",
                    "Visible",
                    "Helpful",
                    "Both",
                    "Unclear",
                ],
                reviews,
            ]
        )
    thumbs = W / "thumbs"
    thumbs.mkdir(exist_ok=True)
    for c in manifest["clips"]:
        video = None
        c["runs"] = [r for r in rows if r["clip_id"] == c["id"]]
        for r in c["runs"]:
            for j, read in enumerate(r["reads"]):
                read["images"] = []
                for i in read["indices"]:
                    out = thumbs / f"{r['run_id']}-{j}-{i}.jpg"
                    if not out.exists():
                        if video is None:
                            video = decode(W / (c["id"] + ".mp4"))
                        out.write_bytes(
                            render(video, i, read["request"].get("frames") or {})[0]
                        )
                    read["images"].append(str(out.relative_to(W)))

    def disagreement(c):
        catches = {
            r["policy"]: r["scores"]["caught"] for r in c["runs"] if not r["error"]
        }
        return (
            c["split"] == "test",
            "adaptive" in catches
            and "matched" in catches
            and catches["adaptive"] != catches["matched"],
            "adaptive" in catches
            and "2fps" in catches
            and catches["adaptive"] != catches["2fps"],
            c["ref"]["onset"] is not None,
        )

    # Keep the scored train example in view until a test run is available.
    if any(r["split"] == "test" for r in rows):
        manifest["clips"].sort(key=disagreement, reverse=True)
    else:
        manifest["clips"].sort(
            key=lambda c: (bool(c["runs"]), c["split"] == "train"), reverse=True
        )
    finding = takeaway(rows, refs, sum(c["split"] == "test" for c in manifest["clips"]))
    write_viewer(W / "index.html", manifest, tables, finding)
    print(
        "Open work/index.html",
        Counter((c["split"], c["ref"]["label"]) for c in manifest["clips"]),
    )
    return tables, finding


def write_viewer(path, manifest, tables, finding):
    payload = json.dumps(
        dict(tables=tables, manifest=manifest, finding=finding), separators=(",", ":")
    ).replace("<", "\u003c")
    template = Path(__file__).with_name("viewer.html").read_text()
    path.write_text(template.replace("/*DATA*/", payload))


def takeaway(rows, refs, planned=None):
    """Compare both gains on identical test defects, excluding any failed arm."""
    good = {
        (r["clip_id"], r["policy"]): r
        for r in rows
        if not r["error"] and r["split"] == "test"
    }
    arms = ("adaptive", "1fps", "matched")
    common = [
        k
        for k in refs
        if refs[k]["label"] != "normal" and all((k, p) in good for p in arms)
    ]
    if not common:
        return "No complete held-out defect triples yet."
    if any(good[k, "adaptive"]["count"] != good[k, "matched"]["count"] for k in common):
        raise ValueError("Unequal frame counts")
    a, b, c = [sum(good[k, p]["scores"]["caught"] for k in common) for p in arms]
    gain = f"On {len(common)} shared test defects, adaptive caught {a}, 1 fps caught {b}, and matched uniform caught {c}. "
    matched = sum(p == "matched" for _, p in good)
    if planned and matched < planned:
        missing = Counter(
            refs[k]["label"]
            for k, p in good
            if p == "adaptive" and (k, "matched") not in good
        )
        detail = ", ".join(f"{n} {label}" for label, n in missing.items())
        return (
            f"Partial matched comparison ({matched}/{planned} clips). "
            + (f"Missing pairs for {detail}. " if detail else "")
            + gain
        )
    same = all(
        good[k, "adaptive"]["scores"]["caught"] == good[k, "matched"]["scores"]["caught"]
        for k in common
    )
    if same:
        return gain + f"Adaptive and matched uniform caught the same {a} of {len(common)} defects."
    return gain + f"Net catches for adaptive vs 1 fps {a-b:+d}, vs matched uniform {a-c:+d}."


def reviewed(rows):
    """Use only human judgments from this run version, including explicit uncertainty."""
    file = W / "reviewed.csv"
    if not file.exists():
        return []
    with file.open(encoding="utf-8-sig") as f:
        reviews = {}
        for rec in csv.DictReader(f):
            if rec["run"] in reviews:
                raise ValueError("One adjudicated review per run")
            reviews[rec["run"]] = rec
    groups = {}
    for row in rows:
        if row["error"] or row["prediction"]["label"] not in LABELS[1:]:
            continue
        key = row["split"], row["policy"]
        group = groups.setdefault(key, Counter())
        group["eligible"] += 1
        rec = reviews.get(row["run_id"])
        if not rec or not rec["reviewer"].strip():
            continue
        visible, helpful = [
            rec[k].lower().strip()
            for k in ("visible_yes_no_unclear", "description_helpful")
        ]
        if not all(x in ("yes", "no", "unclear") for x in (visible, helpful)):
            continue
        group["reviewed"] += 1
        group["visible"] += visible == "yes"
        group["helpful"] += helpful == "yes"
        group["both"] += visible == helpful == "yes"
        group["unclear"] += "unclear" in (visible, helpful)
    return [
        [
            s,
            p,
            *[
                g[k]
                for k in (
                    "eligible",
                    "reviewed",
                    "visible",
                    "helpful",
                    "both",
                    "unclear",
                )
            ],
        ]
        for (s, p), g in sorted(groups.items())
    ]


def timing_coverage(clips):
    """Sampling diagnostics on test PTS only, independent of model decisions."""
    from .model import sample

    test = [c for c in clips if c["split"] == "test"]
    if not test:
        return []
    rows = []
    for policy in ("last", "0.5fps", "1fps", "2fps"):
        frames = eligible = near = after = 0
        for c in test:
            chosen = sample((c["meta"], c["pts"], None), policy, None)
            frames += len(chosen)
            onset = c["ref"]["onset"]
            if onset is None:
                continue
            eligible += 1
            delta = [c["pts"][i] - onset for i in chosen]
            near += any(abs(t) <= 0.5 for t in delta)
            after += any(0 <= t <= 0.5 for t in delta)
        rows.append([policy, len(test), frames, eligible, near, after])
    return rows
