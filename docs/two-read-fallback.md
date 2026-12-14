# What if I stop after two video reads?

On [the green-and-white carton transfer](../demo/videos/007067001654260802596.mp4), the agent asked for six sets of images. It took eight model calls to get a verdict on four seconds of video. Could I let the agent take one overview and one closer look, then switch to 2 fps if it still needs more evidence?

I tried that rule by replaying the saved decisions. **The median time spent on model and tool calls stayed the same, and I lost one detection.** The defect I lost was the one that opened the [cookbook](../README.md).

## When does the fallback kick in?

Look at the first four model calls on that transfer. The agent asked for metadata, then 17 overview images, then nine images near the end of the clip. On the fourth call it asked for another view of the end. That’s where I’d switch.

In the replay, I counted the call that requested the third read, skipped the read itself and used the independent 2 fps decision for the same clip. Those nine full frames bring the total to 35 images. The model called the carton `normal`. It never got to the close-up at 1.70 seconds.

| Path on this clip | Model calls | Images | Verdict | Estimated cost |
|---|---:|---:|---|---:|
| Adaptive | 8 | 49 | Open at 1.70 s | $0.1012 |
| Switch to 2 fps | 5 | 35 | Normal | $0.1372 |

Why did fewer calls cost more? The agent had already made four adaptive calls when I added a full 2 fps request. On this clip that request alone cost about $0.082.

## Replay the rule on every clip

I designed this follow-up after seeing the benchmark results. It’s a retrospective replay of the same clips, separate from the six Phoenix experiments. You can reproduce the [per-clip results](../results/exploratory.csv) from the project root without an API key.

```bash
python -m bench.explore
```

Here’s the decision point in [`bench/explore.py`](../bench/explore.py). The first entry in `reads` is metadata, so three entries mean the agent has received two sets of images.

```python
if len(reads) <= 3:
    return agent, agent["calls"], reads
return fixed, agent["calls"][:4] + fixed["calls"], reads[:3] + fixed["reads"]
```

The switch depends only on the tool requests. I score the selected verdict against the reference afterward. In these traces each model turn before the verdict requested exactly one tool. If your agent can request several tools at once, count individual reads before reusing this code.

## What changed across the 30 test clips?

The rule looked promising on development clips. It switched twice in six transfers and caught three of four defects, up from two. On the test set it switched ten times in 30 transfers, gained no detections and lost one.

**Read the time columns as seconds spent in model and tool calls per clip.** I add those durations first, then take the median and maximum across clips. That leaves out initial video decoding, orchestration and the handoff to 2 fps. This is why adaptive takes 11.35 seconds here and 11.81 seconds end to end in the [measurement record](experiment-results.md).

| Test method | Caught | Onset ±0.5 s | Model calls | Images | Median s | Maximum s | USD |
|---|---:|---:|---:|---:|---:|---:|---:|
| Adaptive | 15/20 | 4/12 | 129 | 891 | 11.35 | 27.53 | 1.88 |
| Two reads then 2 fps if needed | 14/20 | 3/12 | 126 | 1,008 | 11.35 | 22.11 | 3.33 |
| 2 fps | 15/20 | 2/12 | 30 | 402 | 4.03 | 10.40 | 3.60 |

The maximum fell by 5.42 seconds, but each maximum comes from a single clip. Across all 30 transfers the fallback saved just three calls, delivered 117 more images and added $1.45 in estimated cost. All three approaches made a decision on every clip and flagged none of the ten normal transfers.

The lost timing hit came from a different clip. On pick `002043001651754233153`, the reference puts the opening at 1.233 seconds. Both methods caught it. The agent cited 1.70 seconds, just inside the half-second window. The fallback cited 2.50 seconds.

For a faster review queue, I’d test 2 fps on its own first. The replay reuses the original responses, cache behavior and call durations. To measure the actual wait for a reviewer, run the fallback live on fresh clips and time the whole decision.

## What can a reviewer see at the cited time?

The same transfer can look quite different a few frames later. Compare the last two rows below. On pick `012052001654816062991`, the white edges are easier to distinguish at 1.267 seconds than at 0.867 seconds.

These six AI-assisted observations cover five clips and are part of the [30 AI ratings](../results/armbench-ai-citation-review.csv) in the [measurement record](experiment-results.md). For the first six citations in a fixed shuffled order, the review compared the nearest delivered image with nearby source frames. When a timestamp appeared twice, the review used the last view.

| Pick | Policy and cited seconds | What the evidence supports |
|---|---|---|
| 007067001654260802596 | Adaptive 1.700 | White and green panels are angled apart at the gripper. Motion and glare make the exact seam difficult to see. |
| 008004001655298209788 | Matched 0.133006 | The orange cover is already spread flat with the spine between two panels. This frame shows the state but cannot date when it separated. |
| 006102001656332162064 | Adaptive 1.692 | Gray material trails from the clear bag. Reflections obscure the plastic boundary, so protrusion is uncertain. |
| 002027001661355275585 | Matched 1.633333 | The projecting flap, brown interior and dark blue detail are visible beneath the white carton. |
| 012052001654816062991 | Adaptive 0.867 | A pale triangle appears left of the lifted section. The gripper and background make the claimed opening ambiguous. |
| 012052001654816062991 | Matched 1.266667 | The later view shows two white planes at an angle against the darker tote. The V-shaped cue is easier to locate here. |

## Check the two demo traces in AX

The [saved AX query results](../results/ax-verification.json) let you check the original adaptive decisions behind the two examples. The agent requested six reads on the carton it caught and two on the opening it missed. AX returned the expected `Transfer` label and score for each decision. The fallback exists only in the replay.

If you have access to the original AX space, set `ARIZE_SPACE_ID` and `ARIZE_API_KEY` and run `python -m bench.check_ax`. It matches each clip, run, trace and decision span, checks the model calls and delivered frames, then verifies the evaluation and saves a local receipt. It queries existing spans without uploading data or calling OpenAI.
