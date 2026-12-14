# When should a video agent take a second look?

*Evaluating adaptive video sampling with OpenAI and Arize Phoenix*

[Interactive demo](demo/index.html) · [Runnable notebook](cookbook.ipynb) · [Experiment results](docs/experiment-results.md) · [Setup](docs/setup.md)

Imagine you’re building a tool that reviews footage from a warehouse camera. Each clip shows a robot moving a package from one bin to another. If the packaging opens or the item comes apart during the transfer, the tool should flag the clip and tell a reviewer where to pause.

One way to build this is to extract two frames per second and send them to a vision model. For a four-second video, that gives the model roughly eight images to work with.

But what happens if the defect is only visible between two of those images? I could extract more frames from every video, but that means processing more images even when nothing unusual happens.

OpenAI’s December 11 release of [`video_read`](https://developers.openai.com/api/docs/guides/tools-video-understanding) offers another option. The model can inspect a video, choose a portion it wants to examine more closely and request additional frames from that interval.

**Does giving a model the ability to take a second look actually help it catch more defects?**

## 1. Can you spot the defect?

Try the fixed-rate approach yourself. Here are three frames half a second apart from a four-second warehouse video in Amazon’s ARMBench dataset. Watch the green-and-white carton as it leaves the yellow bin. Does it open, or does it just rotate?

| 1.00 s · Lift | 1.50 s · Crossing the divider | 2.00 s · Above the bin |
|:---:|:---:|:---:|
| <img src="demo/images/lift.jpg" width="196" alt="The gripper lifts the carton"> | <img src="demo/images/crossing.jpg" width="196" alt="The carton passes over the divider"> | <img src="demo/images/lower.jpg" width="196" alt="The white carton hangs below the gripper"> |

ARMBench labels this transfer `open`. The detail to look for is easier to see between the last two frames. In this crop from 1.70 seconds, the white carton angles away from the green panel in the gripper. Glare makes the seam hard to see.

<img src="demo/images/read-six.jpg" alt="The carton angles away from the green panel at 1.70 s" width="245">

[Replay the four-second transfer](demo/videos/007067001654260802596.mp4)

I chose ARMBench because it lets me check both parts of the task. Each transfer has a label, and many defects also have a reference frame marking when the damage first appears. A model can spot an open carton and still send the reviewer to the wrong moment.

I built an agent that can revisit the footage and used Arize Phoenix to trace which frames it received. I’ll compare it with a fixed-rate sampler on this transfer, then change one thing. If the agent asks for more images, what happens when I give the same number to the model at evenly spaced times?

Across 30 test clips, **both approaches caught the same 15 of 20 defects when I matched the image count**. They differed in how long a reviewer would wait for an answer and how much each inspection cost.

## 2. Sampling at a fixed frame rate

I started with two frames per second. The clip runs just over four seconds, so I sent nine images to GPT-6.3 Astra, starting at time zero.

I asked the model to classify the transfer as `normal`, `open` or `deconstruction` (the item came apart). It can answer `insufficient` if the evidence is unclear. For a defect, I also asked for the earliest time it can see the damage and a short description of what to look for. I used the same prompt, JSON schema and medium reasoning setting throughout.

What happens if you ask for a frame at 0.50 seconds and the next available image is at 0.75? Labeling it 0.50 would introduce a quarter-second error before the model even sees the image. The sampler takes the first frame at or after each half-second mark and sends its actual presentation timestamp (`pts`). Here’s how I build that request locally.

```python
from pathlib import Path
from bench import media, model

video = media.decode(Path("demo/videos/007067001654260802596.mp4"))
meta, pts, _ = video
chosen = media.indices(pts, 0, meta["duration_seconds"], fps=2)
call = dict(type="sample", call_id="fixed", policy="2fps")
reply, record = media.deliver(video, call, chosen)
frames = reply["output"]["frames"]
body = dict(model.CONFIG, input=model.initial(False, frames))
print(record["times"])
```

For this clip, the timestamps line up exactly with the sampling interval.

`[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]` seconds

When I sent those nine JPEGs and their timestamps to the Responses API, the model returned `normal` with no timestamp. Here’s its description of the transfer.

> The robot lifts the green-and-white carton from the yellow tote and releases it into the gray bin as a single intact package. No opening or separation is visible.

## 3. Letting the model request frames with `video_read`

The close-up in the first example came from 1.70 seconds. The fixed sampler jumped straight from 1.50 to 2.00. Which frames does the model request when it can revisit the video?

I start with a reference to the local clip, `{"type": "input_video_reference", "execution": "client", "video_id": "source"}`. The model can ask for metadata or specify a time range, frame rate and crop. The application decodes each requested view and returns the images with their timestamps.

```text
Send video reference → Model asks for metadata or frames
                                ↓
                       Decode the requested view
                                ↓
                       Return timestamped images
                                ↓
                       Ask again or give a verdict
```

### Reading a Phoenix trace

A **trace** shows what happened during one inspection. Each timed operation in that trace is a **span**. In Phoenix, expand `transfer.decision` to see when the model asked for another view and how long the client took to return it.

| Span | What happened | What to check |
|---|---|---|
| `transfer.decision` | The application inspected one clip using one sampling policy. This parent span groups the steps below. | Which clip and policy? What was the verdict and total latency? |
| `responses.create` | The application sent one request to OpenAI’s Responses API. The model either asked for a tool or returned its verdict. | How many model turns did the decision take? Which consumed the most time or tokens? |
| `video_metadata_call` | The client reported the clip’s duration, dimensions and frame rate. **No images** were sent in this step. | What did the model know about the video before choosing a range? |
| `video_read_call` | The client decoded the requested interval, applied any crop or resize, and returned timestamped images. | Compare the requested range and frame rate with the actual timestamps, count and dimensions. |
| `sample` | The application selected frames for a fixed or matched baseline before calling the model. | Which images did the baseline receive? |

On this clip, Phoenix recorded eight calls to the model. The first requested metadata, the next six requested frames and the last returned a verdict. I wrap the loop in one parent span so I can follow all eight calls and the tools they triggered in the same trace.

```python
# bench/study.py · row contains the run ID, clip ID and policy
span = observe.spans(provider, row)
with span("transfer.decision", "CHAIN") as log:
    row["prediction"] = model.run(video, row, n, span)
```

Here’s the adaptive path through `model.run`, with authentication, budget checks and response validation abbreviated. The order of the last two steps matters. I keep the model’s request in the conversation history, then append the tool’s reply so the model can use it on the next turn.

```python
history = initial(True, [])
for turn in range(12):
    body = dict(CONFIG, input=history)
    body["tools"] = [dict(type="video_read", execution="client")]
    # The runner reserves budget and sets authentication headers before POST.
    response = requests.post("https://api.openai.com/v1/responses",
                             json=body, headers=headers, timeout=180)
    response.raise_for_status()
    output = response.json()["output"]
    calls = [c for c in output
             if c["type"] in ("video_read_call", "video_metadata_call")]
    if not calls:
        break  # Parse the final message using the same schema as the baseline.
    history.extend(output)
    for call in calls:
        history.append(read(call))
```

This time the model returned `open` at 1.70 seconds. It described the white carton swinging away from the green panel.

## 4. Tracing video reads with Phoenix

Before trusting a timestamp, check that the model actually saw a frame from that moment. The easiest place to record that information is in the function that delivers the images.

`deliver` returns two objects. I send the images in `reply` to the model and log `record` in Phoenix. The trace captures the requested interval, actual timestamps, dimensions and latency without storing image data in the trace.

```python
# bench/model.py · inside run()
def read(call, chosen=None):
    with span(call["type"], "TOOL") as log:
        start = time.monotonic()
        reply, record = deliver(video, call, chosen)
        record["seconds"] = time.monotonic() - start
        log(record)
        row["reads"].append(record)
        return reply
```

You can reconstruct the same sequence from the saved Phoenix spans. Find the decision for this clip, select its child spans and sort them by start time.

```python
import json

traces = json.loads(Path("results/trace-examples.json").read_text())["phoenix_traces"]
pick = "007067001654260802596"
spans, decision = next(
    (t["spans"], s) for t in traces for s in t["spans"]
    if s["name"] == "transfer.decision" and s["attributes"]["clip_id"] == pick
)
steps = sorted((s for s in spans if s["parent_id"] == decision["span_id"]),
               key=lambda s: s["start"])
reads = [s["attributes"] for s in steps if s["name"] == "video_read_call"]
print(len(reads), reads[-1]["times"])  # 6 [1.5, 1.566667, 1.633333, 1.7, 1.766667]
```

Notice where the agent went after its initial overview. It inspected the end of the transfer twice before working back toward the lift. Each arrow below pairs a model call with the tool it requested or the answer it returned.

```text
transfer.decision
├─ responses.create → video_metadata_call     4.13 s · 30 fps
├─ responses.create → video_read_call  0.00–4.13 s    4 fps   17 images
├─ responses.create → video_read_call  3.20–3.80 s   15 fps    9 images
├─ responses.create → video_read_call  3.80–4.13 s   10 fps    4 images
├─ responses.create → video_read_call  1.20–3.20 s    4 fps    8 images
├─ responses.create → video_read_call  0.60–1.20 s   10 fps    6 images
├─ responses.create → video_read_call  1.50–1.81 s   15 fps    5 images
└─ responses.create → open at 1.70 s
```

The last read covered 1.50 to 1.81 seconds at 15 fps. Here are all five images the client returned from the 300 × 240 crop.

| 1.500 s | 1.567 s | 1.633 s | **1.700 s · cited** | 1.767 s |
|:---:|:---:|:---:|:---:|:---:|
| <img src="demo/images/read-six-0.jpg" width="133" alt="Returned crop at 1.500 s"> | <img src="demo/images/read-six-1.jpg" width="133" alt="Returned crop at 1.567 s"> | <img src="demo/images/read-six-2.jpg" width="133" alt="Returned crop at 1.633 s"> | <img src="demo/images/read-six.jpg" width="133" alt="Returned crop at 1.700 s"> | <img src="demo/images/read-six-4.jpg" width="133" alt="Returned crop at 1.767 s"> |

The fourth image matches the model’s citation. It’s also one of 49 images the agent received over six reads, including six repeats.

## 5. Did the agent choose better moments or just see more images?

So far, I’ve compared a model that saw nine images with one that saw 49. I can’t tell how much the choice of timestamps helped from that comparison alone.

I gave the uniform sampler 49 images too. For each transfer, I copied just the image count from the adaptive run and spaced that many images evenly across the clip.

```python
# Continue the local example using the recorded decisions.
import json

runs = [json.loads(line) for line in Path("results/decisions.jsonl").read_text().splitlines()]
agent = next(r for r in runs if r["clip_id"] == "007067001654260802596"
             and r["policy"] == "adaptive")
n = sum(read["count"] for read in agent["reads"])
matched = model.sample(video, "matched", n)
assert len(matched) == n
print(n, [pts[i] for i in matched[:3]])  # 49 [0.033333, 0.133333, 0.2]
```

The sampler divides this clip into 49 equal intervals and picks the available frame closest to each midpoint. Here’s how that changes the prediction.

| Opening transfer | Images delivered | Verdict | Time cited |
|---|---:|---|---:|
| Uniform, 2 fps | 9 | Normal | None |
| Adaptive | 49 | Open | 1.700 s |
| Matched uniform | 49 | Open | 1.733 s |

With 49 images, uniform sampling also caught the opening. Its citation was just one source frame later than the agent’s. Both were well over a second late relative to the 0.40-second reference. I scored those two outcomes separately.

## 6. Running a controlled experiment in Phoenix

On the six development clips, the adaptive agent missed both examples of packaging opening. Uniform sampling at 2 fps caught one of them. That gave me a reason to keep a simple fixed rate in the comparison alongside the matched baseline.

I ran each of six sampling policies once on the same 30 held-out transfers. To make the results comparable in Phoenix, I created one versioned dataset and reused it for all six experiments.

Each task gets a clip ID so it can look up the video locally. I store the reference separately for the evaluator. The model never sees the ID, filename, label or reference time.

```python
# From bench/study.py · create the dataset once, reuse it for each policy
ds = px.datasets.create_dataset(
    name=name,
    inputs=[dict(clip_id=c["id"]) for c in clips],
    outputs=[c["ref"] for c in clips],
)

# Simplified successful task path inside each policy experiment
lookup = {c["id"]: c for c in clips}
def task(input):
    r = once(lookup[input["clip_id"]], policy, provider)
    return {k: v for k, v in r.items() if k not in ("calls", "reads", "scores")}

ran = px.experiments.run_experiment(
    dataset=ds,
    task=task,
    experiment_name=phase + "-" + policy,
    evaluators=phoenix_evaluators(),
    retries=0,
    timeout=120,
)
```

The green-and-white carton is a good example of why I scored detection and timing separately. The model correctly flagged damage, but a reviewer pausing at 1.70 seconds would miss the start of the opening at 0.40 seconds.

I also ran into a problem with the annotations. When a clip lists two events, which one should the model’s timestamp match? Picking whichever was closer would make timing look easier. I kept those clips in the detection test and scored timing only when the reference provided one reliable onset.

Phoenix passes the task output and the reference to the evaluators. Here’s the logic from `bench/model.py` condensed into one function. A score of `None` leaves the clip out of that metric. A score of `False` counts it as a miss.

```python
def detection_and_timing(expected, output):
    p = output["prediction"]
    if expected["label"] == "normal":
        return None, None  # Score false alarms separately.
    caught = p["label"] in {"open", "deconstruction"}
    onset, t = expected["onset"], p["time"]
    if onset is None:
        return caught, None  # No reliable reference time.
    in_bounds = t is not None and 0 <= t < output["duration"]
    return caught, caught and in_bounds and abs(t - onset) <= 0.5
```

## 7. Results

All six policies completed all 30 transfers. Here’s how I scored those 180 decisions.

- **30 transfers** included ten normal clips, ten openings and ten deconstructions. I report median time per clip, including decoding and reads, and estimate total cost from usage across all 30 clips.
- **20 defects** make up the detection test. Either defect label counts as a detection. I score the exact subtype separately, and an abstention counts as a miss on a defect.
- **12 defects** had a reliable onset, the time the reference says damage first appeared. Five clips had conflicting labels, two had multiple events and one had an invalid frame index. I count a timing hit only when the model catches the defect and cites a time within half a second of onset.

| Policy | Defects caught | Accurate onset | Images | Median per clip | Estimated total |
|---|---:|---:|---:|---:|---:|
| Last frame | 2/20 | 0/12 | 30 | 3.15 s | $0.32 |
| Uniform, 0.5 fps | 13/20 | 1/12 | 113 | 3.72 s | $1.10 |
| Uniform, 1 fps | 14/20 | 2/12 | 207 | 3.78 s | $1.91 |
| Uniform, 2 fps | 15/20 | 2/12 | 402 | 4.32 s | $3.60 |
| Adaptive | 15/20 | 4/12 | 891 | 11.81 s | $1.88 |
| Matched uniform | 15/20 | 4/12 | 891 | 7.43 s | $7.86 |

At 1 fps, uniform sampling caught 14 defects. The agent picked up two that the baseline missed, but missed one that the baseline caught. That leaves **one extra detection** across the test set.

Matching the image count erased that gain. Adaptive and matched uniform caught exactly the same 15 defects and located the same four onsets within ±0.5 seconds. At 2 fps, uniform sampling also caught 15, though the two methods disagreed on two openings. You can see the second disagreement below.

All three methods caught six openings and nine deconstructions. Each named the right subtype on only ten of the 20 defects. None flagged a normal transfer or abstained. The last-frame baseline also had no false alarms, but it abstained on 28 of the 30 clips.

### Why did 891 images cost so much more in one run?

Adaptive and matched uniform each received 891 images, yet their estimated costs were **$1.88 and $7.86** respectively. Adaptive cost about 76% less and took 4.38 seconds longer per clip at the median.

The usage records help explain the difference. The agent consumed 307,849 input tokens compared with 779,100 for matched uniform. Across its reads, the agent requested smaller crops and resized views and repeated 41 timestamps. Matched uniform sent full views with no repeats. Caching and output tokens also affect the bill. I’d need separate experiments to isolate the contribution of each factor.

![Median latency and estimated cost for 1 fps, 2 fps, adaptive and matched uniform. Adaptive costs least here and takes longest.](demo/images/tradeoffs.svg)

The [full experiment results](docs/experiment-results.md) break down catches by defect type, show which clips each method missed and explain how I checked frame coverage around the start of each event.

## 8. Investigating a missed defect in Arize AX

On the opening clip, the agent caught a defect that 2 fps missed. On this transfer the opposite happened. The fixed sampler flagged a loose flap at 4.0 seconds, while the agent described an intact box.

A natural first check is whether the agent ever saw the frame the fixed sampler cited. Here are the two views at 4.0 seconds. Look for the cardboard edge where the black gripper meets the carton in the gray bin.

| Uniform, 2 fps · **Open** | Adaptive overview · **Normal** |
|:---:|:---:|
| <img src="demo/images/bin-2fps.jpg" width="350" alt="At 4.0 seconds the gripper partially covers a carton in the gray bin"> | <img src="demo/images/bin-adaptive.jpg" width="350" alt="The same 4.0-second frame delivered at a smaller resolution"> |
| **1280 × 560** · 10 frames in the clip | **576 × 252** · 19 frames in the overview |
| `sample` returned 3.50, **4.00**, 4.50 s | `video_read_call` returned 3.767, **4.00**, 4.267 s |

Both methods received the same source frame. I’ve displayed the images at equal width, but the agent’s overview was only 576 × 252 pixels. It’s worth checking whether the agent ever asked for a closer view.

Further down the trace, there’s a second read of the gray bin from 3.60 to 4.63 seconds at 7 fps. It returned eight more images. This one, at 4.033 seconds, is the closest to the fixed sampler’s citation.

![Actual 330 × 280 crop at 4.033 seconds. The gripper obscures part of the carton edge.](demo/images/bin-revisit.jpg)

The gripper obscures part of the edge even in this crop. The overview timestamps rule out a skipped frame at 4.00 seconds, but the trace alone can’t tell you why the model missed the opening. To test whether resolution mattered, I could replay the same sequence at two sizes, keeping the timestamps, prompt and surrounding frames fixed.

### Finding similar cases in AX

1. In the AX spans table, filter by `eval.Transfer.label = 'miss'` and group by sampling policy. The native `Transfer` evaluation checks detection. A correct detection with a late citation won’t appear in this filter.
2. Find the adaptive decision for pick `007074001653003744752`. Copy its trace ID, clear the filter and search for that trace. Only the decision carries the evaluation, so leaving the filter on can hide its child spans.
3. Open each `video_read_call`. Compare the requested interval and frame rate with the returned `times`, `count` and `size`. Then open the `sample` span for the same pick at 2 fps and look for the cited timestamp in both sets of frames.

## 9. Choosing a sampling strategy

For a review queue where speed matters, I’d start with 2 fps. On these clips it matched the agent’s detection count in about a third of the time. If reviewers need to find the start of an event, the agent’s two additional timing hits are worth testing on more footage.

| If your priority is… | Start with… | Why |
|---|---|---|
| Quick decisions | 2 fps | Same catch count as adaptive in about a third of the median time |
| Timing or model spend | Adaptive reads | Two more accurate onsets than 2 fps at about half the estimated cost |
| Testing whether selection helps | Matched uniform | Controls the number of images per clip |
| Diagnosing a miss | Inspect delivered timestamps and views | Separates missing coverage from an error despite coverage |

The test set was deliberately balanced by class and came from the first 4 GiB of the archive. With one run per clip, I can’t estimate performance across a warehouse. I don’t have human ratings to show whether better timing translates into time saved during review.

To repeat the comparison on your own videos, set aside unseen clips, including normal ones. Ask reviewers how close a citation needs to be to help them find an event. Use that tolerance when you score the runs.

Run a fixed rate and the agent with the same instructions. Record the timestamps and dimensions of every delivered image, including repeats. Then match the image count **on each clip**. Compare the cases only one method caught, and check false alarms, abstentions, latency and cost before choosing a policy.

I also tried limiting the agent to two visual reads in a [retrospective replay of a two-read fallback](docs/two-read-fallback.md). Whenever it requested a third read, I substituted the existing 2 fps answer. The fallback caught one fewer defect and raised estimated cost from $1.88 to $3.33. On this sample, 2 fps alone had a lower median sum of model and tool times. A live test would be needed to measure end-to-end latency for the fallback.

---

## Explore the study

To play the [interactive demo](demo/index.html), download and extract the repository, then open `demo/index.html` in a browser. Keep the `videos/` folder beside it. You can inspect both clips and the frames the model received without an API key.

| If you want to… | Open |
|---|---|
| Work through the examples with saved outputs | [Runnable notebook](cookbook.ipynb) |
| Check the scores, paired comparisons and limitations | [Experiment results](docs/experiment-results.md) |
| See what happened when I limited the number of reads | [Two-read fallback](docs/two-read-fallback.md) |
| Verify the saved results or run a new experiment | [Setup and verification](docs/setup.md) |

The [recorded decisions](results/decisions.jsonl), [Phoenix traces](results/trace-examples.json) and [AX verification](results/ax-verification.json) are in `results/`.

Video and annotations © Amazon [ARMBench](https://huggingface.co/datasets/amazon/armbench-defect-video), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Frames extracted, cropped or resized for this study.
