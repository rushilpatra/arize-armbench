# Five minutes with one carton

Open [the first clip](../panel/index.html#007067001654260802596) with the evidence hidden. In separate tabs, open [the reverse case](../panel/index.html#007074001653003744752/reads) and [the cookbook](../README.md). If you have the original Phoenix installation, prepare the comparison and the opening trace using the steps below. For an offline walkthrough, use the trace in section 4, the comparison in section 5 and the results in section 7.

### 0:00–0:45 · Play the transfer

Play the clip once. Ask **“Did the carton open? Where would you pause?”** Give the audience a moment, then reveal the reference.

“ARMBench says it opened. I chose these warehouse videos because they let me check both answers. We have a label for each transfer and, in many cases, a frame marking when the damage first appeared.

I built an agent that can ask for another look at the video. At two frames per second the model saw nine images and called this carton intact. The agent caught the opening. Let’s see what it saw.”

### 0:45–1:45 · Follow one decision through Phoenix

Open the adaptive trace for `007067001654260802596`. Expand **transfer.decision** and point to the alternating model and tool spans.

“Each `responses.create` is one turn with the model. First it asked for metadata. Then it requested six sets of frames before giving its answer. I logged the images’ actual timestamps because the decoder can return a frame later than the time we requested.”

Open the sixth **video_read_call**. Show the request for 1.50 to 1.81 seconds at 15 fps and the five returned timestamps. Click **1.700 s** in the last adaptive strip in the demo.

“See how the white carton angles away from the green panel? That’s the frame the agent cited. The reference puts the opening at 0.40 seconds. I gave it credit for detection, but it was 1.30 seconds late.”

### 1:45–2:35 · Give the baseline the same number of images

“Here’s the problem with that first comparison. The agent got 49 images. The baseline got nine. Would we still need the agent if we sent 49 evenly spaced images?”

In the Phoenix comparison, show the same pick under **test-2fps**, **test-adaptive** and **test-matched**. Point to the clip ID in the task input and the separate reference.

“I reused one Phoenix dataset for all six policies. The application uses the ID to find the video. Only the evaluator gets the reference. For the matched run, I copied just the agent’s image count for each clip. On this one, uniform sampling also caught the opening, just one frame later.”

### 2:35–3:35 · Check whether that result holds

Show the table in section 7. Point to the detection and onset columns.

“Of 30 transfers, ten were normal and 20 had defects. Eight defects had conflicting, multiple or invalid event annotations. I kept all 20 for detection and scored timing on the 12 with a clear onset. A citation had to land within half a second.

Against 1 fps, the agent caught two extra defects and lost one. Once we matched image counts, both methods caught exactly the same 15 defects and located the same four onsets. Neither flagged a normal transfer.”

### 3:35–4:15 · Investigate the opposite mistake

Switch to pick `007074001653003744752`. Click **4.000 s** under 2 fps and compare the overview in section 8.

“Here 2 fps caught the loose flap and the agent missed it. My first question was whether the agent skipped that moment. Both traces show 4.00 seconds. The agent got a smaller view, then a crop just afterward. To test whether size mattered, I’d replay the same frames at two resolutions and keep everything else fixed.”

### 4:15–5:00 · Choose a starting point

Show the cost and latency chart in section 7.

“Adaptive and matched uniform each received 891 images. The agent used fewer input tokens and cost about $1.88 versus $7.86 for matched uniform across all 30 clips. It took longer to answer.

For a fast review queue, I’d start with 2 fps. It caught 15 defects too, with a median of 4.32 seconds versus 11.81 for the agent. If finding the start matters, I’d test whether the agent’s timing advantage holds on fresh clips. Here it located four onsets versus two at 2 fps.

On your own videos, match the image count per clip, then open the traces where the methods disagree. Check what actually reached the model.”

## Presenter reference · Phoenix

On the original machine use [local Phoenix](http://localhost:6006) and [the test experiments](http://localhost:6006/datasets/RGF0YXNldDoz/experiments). Include December 13, 2026 in the trace time range. The opening adaptive trace is `23c818851871a09a507e3d6a407d68c5`. The offline [trace export](../panel/trace-examples.json) includes both adaptive examples and smoke.

1. Open **Datasets & Experiments** and choose `armbench-d96a4192d1609f0b-test`.
2. Select **Experiments**, select `test-2fps`, `test-adaptive` and `test-matched`, then **Compare**. Choose the matched run with 30 successful decisions. Locate the same clip_id in the input column.
3. Expand the reference and outputs. Check caught, exact correctness, abstention and localization individually. Open the run trace from the selected cell. Use the output trace_id to find the original decision on a cached task. Use the Traces button on the adaptive experiment row to reach its experiment-specific Phoenix project. The original adaptive project is `Experiment-f5510af49c8d977f50c68bc2`. AX uses `armbench-second-look`.

[Phoenix experiment guide](https://arize.com/docs/phoenix/datasets-and-experiments/how-to-experiments/running-experiments) · [client implementation](https://github.com/Arize-ai/phoenix/tree/main/packages/phoenix-client).

## AX navigation for follow-up questions

1. In the AX space open **Projects**, **armbench-second-look**, **Traces** and the spans table. Include December 13, 2026 in the time range for the original run. For later reruns use the new dates and IDs.
2. Filter for evaluation **Transfer** with label **miss**. The [AX span query](https://arize-client-python.readthedocs.io/en/latest/spans.html) used by `python -m bench misses` is `eval.Transfer.label = 'miss'`. The command groups this workspace's test matches by policy and reference class, within the latest 1,000 matching spans in seven days. A blank query can also reflect ingestion delay or the time window.
3. Find adaptive trace `c555b945f835fda35cc980a6d1026557` for this open miss. Search for its trace ID after clearing the evaluation filter so child spans appear. Open **transfer.decision**. Check run_id, policy, truth, miss and near_onset. Inspect **video_read_call** children. Compare request.start_seconds, end_seconds, frames.fps, crop and size inside the request JSON against times, count and seconds. Open **responses.create** for usage. For fixed frames use **sample**.
4. Click the matching local thumbnails. Classify the miss as missing coverage, obscured detail, visible but misinterpreted, or uncertain. Do not infer visual evidence from the interval alone.

**Transfer** is submitted through `spans.update_evaluations` with the decision span ID, label, score and explanation. A correct binary decision earns 1. An abstention earns 0. Caught and miss ignore subtype. The remaining scores, reference class and read metadata are custom span attributes. The [AX readback receipt](../panel/ax-check-20261214T080033Z.json) confirms both native evaluations. Compare the miss with the caught trace `23c818851871a09a507e3d6a407d68c5` and its six video reads. [AX evaluation guide](https://arize.com/docs/ax/cookbooks/evaluation/evaluations-quickstart) · [Arize OpenTelemetry](https://github.com/Arize-ai/arize-otel-python).

