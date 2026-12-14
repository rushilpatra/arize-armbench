# Measurement record

**Would the agent catch more defects if we let it choose when to look?** At one frame per second, uniform sampling caught 14 of 20 defects. The agent caught 15. Give the uniform sampler the same number of images as the agent on each clip, and it catches exactly the same 15 defects.

The more useful choice for these transfers comes down to how quickly you need an answer and how precisely you need to find the opening. Here’s how we measured both in the [cookbook](../README.md).

## How did the six policies compare?

We ran each policy once on the same 30 held-out transfers. The **median** covers the whole decision for one clip, including decoding and tool calls. **Images** and **USD** are totals across all 30 clips. We estimated cost from recorded token usage at standard rates.

Of the 30 transfers, ten were normal. The other **20** included ten packaging openings and ten items that came apart. Either defect label counts as a catch. The open and deconstruction columns group catches by the reference label. Exact subtype also requires the model to name the right defect.

For **12** defects we could identify a single onset, the moment the reference says the damage first appeared. To earn timing credit, the model had to catch the defect and cite a time within half a second of onset. A miss stays in that denominator.

| Method | Caught | Open | Deconstruction | Exact subtype | Onset | Median s | Images | USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Last | 2/20 | 0/10 | 2/10 | 0/20 | 0/12 | 3.15 | 30 | 0.32 |
| 0.5 fps | 13/20 | 4/10 | 9/10 | 7/20 | 1/12 | 3.72 | 113 | 1.10 |
| 1 fps | 14/20 | 6/10 | 8/10 | 9/20 | 2/12 | 3.78 | 207 | 1.91 |
| 2 fps | 15/20 | 6/10 | 9/10 | 10/20 | 2/12 | 4.32 | 402 | 3.60 |
| Adaptive | 15/20 | 6/10 | 9/10 | 10/20 | 4/12 | 11.81 | 891 | 1.88 |
| Matched | 15/20 | 6/10 | 9/10 | 10/20 | 4/12 | 7.43 | 891 | 7.86 |

No policy flagged any of the ten normal clips. The last frame alone rarely gave the model enough evidence to decide. It abstained on all ten normal transfers, all ten openings and eight deconstructions. The only other abstention was one opening at 0.5 fps. An abstention on a defect counts as a miss. On a normal clip it stays in the denominator for false alarms.

## Did the methods catch the same defects?

Compare the [paired results](../panel/test-paired.csv) one clip at a time. Equal totals can hide different mistakes.

| Baseline | Only adaptive caught it | Only the baseline caught it | Net extra catches with adaptive |
|---|---:|---:|---:|
| Last frame | 13 | 0 | 13 |
| 0.5 fps | 3 | 1 | 2 |
| 1 fps | 2 | 1 | 1 |
| 2 fps | 1 | 1 | 0 |
| Matched uniform | 0 | 0 | 0 |

At **2 fps**, both methods caught 14 defects and missed four together. Each caught one opening the other missed. Both caught nine of the 12 defects with reliable onsets. Among those nine, adaptive located four on time and 2 fps located two.

With **matched uniform**, all 30 predicted labels agreed with the agent’s. Both methods also located the same four onsets within tolerance. On this sample we found no detection advantage from letting the agent choose its timestamps once we matched image counts.

### Why did 891 images cost $1.88 with adaptive reads and $7.86 with matched uniform?

The counts match on every clip, but the views differ. Adaptive requested crops and smaller images and repeated 41 timestamps. Matched uniform sent full views without repeats. The model processed 307,849 input tokens for adaptive and 779,100 for matched uniform.

Adaptive cost about 76% less than matched uniform and took 4.38 seconds longer at the median. Compared with 2 fps, adaptive cost about 48% less and took 2.7 times as long. We’d need separate tests to isolate the effects of cropping, resolution, compression and caching.

## Inspect the two disagreements

Open the [offline demo](../panel/index.html) to replay either transfer. The [decision log](../panel/decisions.jsonl) links each prediction to its trace. The [Phoenix export](../panel/trace-examples.json) records the tool requests and the views the client returned.

**The green-and-white carton · `007067001654260802596`.** At 1.70 seconds the white carton angles away from the green panel. The agent caught the opening with 49 images. At 2 fps the model saw nine and called the package intact. Matched uniform also caught it with 49 images and cited 1.733 seconds. Both citations came more than a second after the reference onset of 0.40 seconds.

**The loose flap · `007074001653003744752`.** At 4.00 seconds a cardboard edge protrudes beside the gripper. The 2 fps model flagged the opening, 3.77 seconds after the reference onset of 0.233 seconds. The agent received frame 120 in its overview and frame 121 in a crop. It still called the transfer normal. Matched uniform also returned normal with the same image count, 27.

| Trace in Phoenix | Green-and-white carton | Loose flap |
|---|---|---|
| Adaptive | `23c818851871a09a507e3d6a407d68c5` | `c555b945f835fda35cc980a6d1026557` |
| 2 fps | `f0a85f262deff2101d551c15c61dff6d` | `d88f9f442e52501ea7591b8e79d1b918` |
| Matched uniform | `4525b3e49fb40f68e3f941f0efeccea8` | `205723e30686331e574c92dd73d21cac` |

## Did a frame arrive after the damage appeared?

Consider pick `001021001656332162064`. The opening starts at 2.422 seconds. At 1 fps, the two nearest images arrive at 2.024 and 3.019 seconds. Only the earlier image falls within half a second of onset. The package could still be intact in that frame.

At 2 fps, the model also gets an image at 2.522 seconds, just 100 milliseconds after onset. We checked how often each fixed sampler gave the model that opportunity. The frame totals cover all 30 transfers. Each timing column counts eligible clips with at least one frame in the specified window.

| Sampling | Frames | Within ±0.5 s | From onset to +0.5 s |
|---|---:|---:|---:|
| Last | 30 | 0/12 | 0/12 |
| 0.5 fps | 113 | 11/12 | 2/12 |
| 1 fps | 207 | 12/12 | 2/12 |
| 2 fps | 402 | 12/12 | 12/12 |

At 1 fps, ten of the 12 events had only earlier frames inside the scoring window. At 2 fps, all 12 had a frame at or shortly after onset, yet the model earned timing credit only twice. When you investigate a late citation, check the delivered frames before changing the sampling rate.

The 12 eligible events include nine openings and three deconstructions. We excluded five clips with conflicting labels, two with multiple matching events and one with an invalid frame index from timing only. This coverage check leaves the original ±0.5-second scoring rule unchanged.

## Could someone find the defect from the description?

For all 15 adaptive catches, the nearest delivered image was within 3.4 milliseconds of the cited time. To check what those images showed, we asked ChatGPT to judge visibility in the frame and whether the description helped locate the change in context.

The [AI review](../panel/armbench-ai-citation-review.csv) covers one adaptive and one matched citation for each of the same 15 defects. It excludes misses. The [six examples in the follow-up](FOLLOWUP.md) are part of these 30 ratings.

| Policy | Visible | Visibility unclear | Helpful | Helpfulness unclear |
|---|---:|---:|---:|---:|
| Adaptive | 5/15 | 10/15 | 12/15 | 3/15 |
| Matched uniform | 10/15 | 5/15 | 15/15 | 0/15 |
| Combined | 15/30 | 15/30 | 27/30 | 3/30 |

For 12 citations, ChatGPT judged the description helpful while the image remained ambiguous. It gave no outright “no” ratings. A description can direct attention to the right edge of a carton even when glare hides the seam. These AI ratings can’t tell us how much time a person would save or which policy they’d prefer.

## Which videos did we use?

The first 4 GiB of the ARMBench archive contained 1,643 complete MP4s. We selected two training clips per class for development and ten test clips per class for evaluation. That used every test opening in this part of the archive. This deliberately balanced sample can’t tell us how common defects are in a warehouse.

| Split | Normal | Open | Deconstruction | Selected |
|---|---:|---:|---:|---:|
| Outside official splits | 1,303 | 0 | 0 | 0 |
| Train | 106 | 28 | 25 | 6 |
| Test | 158 | 10 | 13 | 30 |

All 36 selected clips passed checksum and decoded timestamp checks. The [manifest](../manifest.json) records the source revision, pick IDs, checksums, events and frame presentation times. We skipped empty `nan` annotations and accepted whole frame numbers stored as decimals.

On development clips, 1 fps missed both openings. At 2 fps the model caught one of them, `008134001656992144116`. We had planned to add the last frame to 1 fps if that frame alone recovered a miss. It produced six abstentions, so we kept the six original policies. On the test set, the extra catch at 2 fps came from a deconstruction, `008004001655298209788`. Both rates missed four openings.

## Check the recorded run

Run `python verify.py` from the project root to check the saved decisions, tables, clips and AX receipts offline. The verifier checks the citation records against the decisions. It doesn’t judge what’s visible in an image.

The [protocol](../panel/protocol.json) applies to 36 development decisions and 180 held-out decisions. Across 216 decisions, the application made 336 API calls with no recorded API errors. Each held-out policy produced 30 decisions and 180 evaluator results in Phoenix.

| Split | Sum of decision times | Estimated cost |
|---|---:|---:|
| Development | 222 s | $2.80 |
| Held out | 1,089 s | $16.67 |
| Total | 1,311 s | $19.47 |

The budget ledger recorded $19.55. The table uses reported token usage and excludes setup and reporting time. For planning a new run, sample all policies first. Our first normal clip cost $0.04403 with adaptive reads. Extrapolating its average request cost gave us a $3.57 estimate for the study. Once we ran all six methods on development clips, we projected $14.00 for the held-out clips alone.

### What did AX confirm?

The first [smoke trace](../panel/trace-examples.json) covers training pick `006050001653576183360`. The agent returned `normal` in 12.49 seconds after a 14-image overview and a five-image crop. Four model calls used 6,327 input tokens and 151 output tokens. We queried AX to confirm the decision and both reads. AX also accepted the evaluation upload.

| Smoke identifier | Value |
|---|---|
| Run | `cca5b79145d54681ae72a4c358bd82ba` |
| Trace | `39509b6bf30779877c38a581987e6440` |

For the two adaptive demo traces, we also queried the native `Transfer` evaluations. The [December 14 AX receipt](../panel/ax-check-20261214T080033Z.json) confirms both labels and scores and all eight reads, including the requested intervals, frame options, returned counts and timestamps.

| Pick | Model calls | Video reads | Native Transfer | Score |
|---|---:|---:|---|---:|
| `007074001653003744752` | 4 | 2 | miss | 0 |
| `007067001654260802596` | 8 | 6 | caught | 1 |

Each trace also contains a metadata call and a decision span. The score checks detection only. The carton earned a 1 even though the agent cited the opening late. We checked these two selected test traces out of 30 adaptive decisions.

### Check your sampler with a missing frame

Run `python -m pytest -q tests/test_bench.py::test_real_decoder_and_ticks`. The test removes a frame from a generated FFmpeg clip. Watch what happens to the second request.

| Source | Seconds |
|---|---|
| Requested at 2 fps | 0, 0.5, 1, 1.5 |
| Displayed frames in the two-second fixture | 0, 0.25, 0.75, 1, 1.25, 1.5, 1.75 |
| Returned by the sampler | 0, 0.75, 1, 1.5 |

The sampler returned the next available frame, 250 milliseconds late. Logging the requested tick would put the wrong time on that image. Record the decoded presentation timestamp instead.

### Reproduce the tables

The [outcomes CSV](../panel/test-outcomes.csv) uses `Parts` for deconstruction. `Abstain N`, `A O` and `A D` count abstentions on normal, open and deconstruction clips. In the paired CSV, `Δ USD*` subtracts baseline cost from adaptive cost for the eligible pairs in that row. Use the first table above for total policy costs.

For a new paid run, follow [setup](SETUP.md) and run `python -m bench full`. With local results and videos available, `python -m bench report` generates the outcomes, paired comparisons and timing coverage in `work/`.
