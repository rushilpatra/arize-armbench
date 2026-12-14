# Reproduce the study

[Return to the cookbook](../README.md)

## Verify the recorded study without API keys

For a local audit with Python 3.11 and FFmpeg installed, run these commands in the extracted directory. Skip the installation if the dependencies are already available.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python verify.py
python -m bench.explore
```

The last command regenerates `panel/exploratory.csv` from saved decisions. The verifier checks the six original policies and saved decisions against the manifest and protocol, recomputes scores and frame selections, verifies per-call pricing, compares both test CSVs and checks the demo video hashes. It uses the same sampling and scoring functions as the benchmark. It neither contacts external services nor downloads the source archive.

Open [three recorded traces](../panel/trace-examples.json) to follow the two demo decisions and the smoke run. The file includes the local receipt from the AX smoke query. Its spans come from Phoenix. The original Phoenix database and AX account are private. A fresh run creates its own traces and IDs. The offline evidence is separate from the live cache, so starting a new study incurs new charges.

The proposed last-frame intervention never triggered on development. The original six policies are the only measured methods. See [the measurement record](RESULTS.md) for human review coverage.

## Paid reproduction · Mac smoke test

With Python 3.11 and FFmpeg installed, double-click `Smoke.command` in Finder or run `./Smoke.command` in your credentialed Terminal. It installs dependencies, starts or reuses local Phoenix, acquires the bounded clip set, opens the viewer and runs only smoke. Missing credentials are prompted locally with hidden input. Leave the window open while inspecting Phoenix. The launcher never starts the full benchmark.

After a successful smoke run, use `./Full.command` from the same directory. It checks the smoke receipts, reuses Phoenix or starts it, prompts once for missing keys and runs development and test with a default $60 cap. It prints development failures and checks the projected remaining spend before test. Keep Terminal open. Re-run the same command to resume.

## 1 · Manual setup for live runs

Use Python 3.11, FFmpeg with ffprobe and ffplay, and a local Phoenix server. Allow about 6 GiB of free disk for the default prefix plus working files. The decoder holds one short clip uncompressed in memory.

```sh
brew install ffmpeg python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m venv work/phoenix-env
work/phoenix-env/bin/python -m pip install -r requirements-phoenix.txt
work/phoenix-env/bin/phoenix serve
```

The notebook uses only the bundled study. Live runs write to `work/`. Keep a separate copy of the original package. Running `python -m bench.panel` replaces the bundled decisions and demo with your own results. Historical traces, receipts, stills and narrative belong to the original study only.

The benchmark environment uses only the Phoenix client. The server runs separately because Phoenix 20.26.1 imports a logging handler unavailable in OpenTelemetry 1.46.1. If migrating an older checkout with both installed in `.venv`, run `.venv/bin/python -m pip uninstall -y arize-phoenix` once. Keep `arize-phoenix-client` installed.

Leave Phoenix running. In a second terminal activate the same environment. Inject secrets from your shell or password manager. No dotenv loader is used. The AX key needs project read and write, span read and evaluation update access. Use the actual space ID. Smoke creates `armbench-second-look` there if missing, which also requires project creation access. Phoenix assigns an experiment-specific project name to captured spans. The HTTPS exporter sets the stable project name on the AX copy only. When the saved smoke decision is missing from AX, the runner retrieves its original spans from Phoenix, forwards the missing ones with their recorded IDs and timestamps, and checks AX again. The OpenAI project must have Astra access.

```sh
source .venv/bin/activate
export OPENAI_API_KEY='...'
export ARIZE_SPACE_ID='...'
export ARIZE_API_KEY='...'
export CAP_USD=60
```

The initial environment had OpenAI Python 1.58.1, which lacked Responses support. No OpenAI SDK is required. [bench/model.py](../bench/model.py) uses HTTPS directly. A run sends sampled JPEGs to OpenAI and prediction text, identifiers, scores and timing metadata to AX and local Phoenix. It keeps media URLs and encrypted reasoning in memory during stateless replay. Avoid enabling additional automatic HTTP or LLM instrumentation that records bodies.

## 2 · Play and audit the data before spending

```sh
python -m bench acquire
python -m bench play
open work/index.html
```

Choose one representative of each available class, play it blind, then click **Reveal evidence**. Use `python -m bench play --id PICK_ID` for a specific file. On the first pass check the pick, the release and any visible defect against the printed presentation timestamps (PTS) and event index in `manifest.json`. Inspect neighboring frames for index ambiguity. Keep test footage out of prompt development.

[Amazon ARMBench](https://www.armbench.com/defects.html) · [official video redistribution](https://huggingface.co/datasets/amazon/armbench-defect-video) · [paper](https://arxiv.org/abs/2303.16382) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit Amazon for the videos and annotations. This study selects clips, normalizes labels, extracts JPEGs and adds timing overlays. The tiny archive was image-only in the supplied preliminary check.

[Acquisition](../bench/data.py) resolves the dataset commit, downloads the JSONL, split CSVs and normalized label Parquets, and checks split membership by pick ID. It requests bytes starting at zero of the video tar.gz, stops after **4096 MiB** even if Range is ignored, and retains only complete MP4 members. The included manifest fixes the 4 GiB download even if you set `PREFIX_MIB`. Only a new study in a separate directory without a manifest can use another prefix, up to 8192 MiB. Metadata downloads are separately bounded. The command never requests a complete local copy of the 254 GiB release.

The first decodable silent clips per class in archive order fill up to two official train slots and ten official test slots. Picks outside both lists only contribute to coverage. The archive order can correlate with collection conditions. Check the coverage disclosure in the viewer and the selected counts printed by the CLI. Underfilled classes stay underfilled. This is a stratified diagnostic sample, unsuitable for estimating warehouse prevalence or deployment precision.

The first successful acquisition writes `manifest.json` with revision, byte limit, member hashes, split, source PTS, labels, raw events, eligibility flags and selection method. Save this file with any reported results. Re-running checks local SHA-256 or reconstructs the same selection at the pinned revision. Use a fresh directory for a different sample. Never mix studies or search prefixes based on test performance.

## 3 · Run one path, then the study

| Command | What it does |
|---|---|
| `python -m bench smoke` | Acquire if needed, run one train pick with client video reads, check the Phoenix experiment and evaluations, poll AX for the decision span, then submit the native AX evaluation. |
| `python -m bench dev` | Reuse smoke, run development policies, freeze the design, and print projected test time and cost. |
| `python -m bench full` | Run or resume every stage in order, including held-out and reporting. |
| `python -m bench report` | Rebuild the viewer, CSV tables and blank review sheet from disk without model calls. |
| `python -m bench misses` | Query AX for missed test defects and join to the local read logs. |

Once configured, **`python -m bench full`** is the single resume command. Use `FPS=0.5,1,2,4 python -m bench full` to add 4 fps before development. The 1 fps anchor always runs. One repetition per clip and policy. At target size the six policies require 216 decisions including smoke, plus up to 36 for the development intervention. Adaptive decisions can take up to 12 HTTP turns. This run took about 22 minutes of summed decision time plus setup and service overhead. Actual elapsed time depends on reads and network. Use the development projection in `work/runs/<version>/protocol.json` once available. Development failures can bias this projection low.

A successful smoke run prints its pick, reference, prediction, usage per turn, estimated spend, Phoenix receipt and trace ID. The projection in `work/runs/<version>/smoke-summary.txt` counts smoke once, assumes the same adaptive turn count per clip and one request per other policy, and prices all requests at the smoke average. The optional terminal policy is listed separately. Treat this as a first approximation since frame counts and caching differ. Replace it with the development estimate before interpreting costs.

**Budget.** [Standard Astra rates](https://developers.openai.com/api/docs/models/gpt-6.3-astra) and [cache accounting](https://developers.openai.com/api/docs/guides/prompt-caching) drive the usage-derived USD column. It includes input, cached input, reported cache writes and output on every turn. It is an estimate, subject to pricing changes, service discounts and unavailable usage on errors. The separate conservative ledger in `work/spend.json` reserves $21.18 before each POST, allowing the full 1.05M context at the long-context default 30-minute write rate and 3,000 output tokens. It settles completed calls to standard usage pricing when the API reports the cache breakdown, retains conservative pricing for incomplete breakdowns, and keeps the reserve on ambiguous network failures. A cap below $21.18 permits no calls. To increase your total limit, run `CAP_USD=100 python -m bench full`. Keep the ledger and use one workspace. This guard covers only this runner at the documented prices.

**Resume.** A single-process lock protects the ledger. A completed result is keyed by manifest, model configuration, model and media code, pick and policy. Phoenix receipts use .done files. Restarts reuse saved decisions even if an experiment needs re-submission. The first adaptive development result links back to its original smoke trace. Cached tasks return the original IDs without re-emitting model calls. Failed rows remain separate. Use `RETRY_ERRORS=1 python -m bench full` to retry failed decisions before development freezes or for test failures. Interrupted in-flight decisions can incur repeat charges. Prior failed attempts and the ledger are retained. Restoring a deleted Phoenix database requires re-submitting experiments and cannot recover original traces from JSON alone.

## 4 · Understand the controls

All policies use the same versioned question, strict JSON schema, medium reasoning, model and output limit. No pick ID, filename, split, event time or reference crosses the model boundary. Only pulled media and timestamps, technical metadata, the shared prompt and previous model turns go into requests. Phoenix receives the pick key as task input and a separate evaluator reference.

* **Last** sends the last decoded image. **Fixed** starts at zero, advances in 1/fps steps and chooses the first displayed frame on or after each tick, deduplicating within a read. Timestamps come from ffprobe presentation order, cross-checked against the FFmpeg decode count.
* **Adaptive** declares a client video reference named `source`. The loop handles metadata, repeated reads, exclusive interval ends, pixel crops before resize, JPEG encoding and unavailable reads. It replays full model output including compression and encrypted reasoning. Silent single-track sources only. Limits include 500 sampling ticks per read, 48 MiB JPEGs per delivery and 190 MiB serialized replay. Exceeding the replay or turn limit produces a failed run.
* **Matched** counts delivered images across reads, including duplicates, excluding metadata and replay. It fills equal-duration bin centers with nearest source frames in order, preserving distinct frames when possible. More slots than frames can repeat. A zero-frame or failed adaptive result cannot produce a match. This control equates image count. Crops, resolution, compression, repeated images, multi-turn context, tokens and cost may differ.
* **Development intervention** tests a specific failure. If 1 fps misses a train defect caught by the last frame, append the terminal frame to 1 fps unless already present. Record triggering IDs and freeze before test. This is a conditional hypothesis. Without a triggering observation there is no improved policy to claim.

## 5 · Read the output

Open `work/index.html` and click **Reveal evidence** to see the timelines and tables. It prioritizes test disagreements between adaptive and matched, then disagreements with 2 fps and eligible onsets. Each green tick seeks the source clip. Each strip reconstructs the actual crop and output size from the logged indices. Shading shows requested time and coral shows eligible onset. The result JSON stores request IDs, payload hashes, response IDs, per-turn usage, read parameters, timestamp lists, timings, errors and decision text. Replay hashes are for audit. Encrypted content and media payloads are omitted.

Use `work/test-outcomes.csv` and `work/test-paired.csv` for the main comparison. Train tables support debugging. Read numerator and denominator together. A 0/0 cell is undefined.

| Measure | Denominator and success rule |
|---|---|
| Caught, open, parts | Successful runs on true defects or that reference subtype. Either defect prediction counts. |
| Subtype | All successfully run defects. Only the exact subtype succeeds. |
| False flags | Successfully run normal picks. Either defect prediction is a flag. |
| Abstain | Each reference class separately. Insufficient evidence misses a defect and avoids a false alarm on normal. It earns no exact-label credit. |
| Onset | All successfully run defects with one valid matching event and no conflicting damage event. A defect prediction must cite an in-bounds time within ±0.5 s. Missing citations and misses fail. The conditional column restricts to caught eligible events. |
| Paired | Only shared successful picks in the applicable class. Adaptive-only minus baseline-only gives net additional outcomes. For false alarms a positive net hurts. Cost difference uses the same subset. |
| Latency and usage | Median successful decision time including decode and reads, summed successful frames, repeats and input tokens. USD sums reported usage including billed failed turns in the active rows. The ledger also covers earlier attempts. |

Assume zero-based event indices and inspect against decoded PTS. Whitespace is stripped. Multiple matching events, conflicting damage classes, missing matches and out-of-range indices stay in detection but leave onset scoring. Never clamp an invalid event to the last frame. The tolerance is half the 1 fps interval. A later image can still show real damage.

**Human review.** Copy `work/review-template.csv` to `work/reviewed.csv`. Review all flags including false alarms, plus ambiguous and missed picks for diagnosis. Hide policy and reference columns while judging. At the cited time inspect the nearest displayed source frame and the nearest delivered thumbnail. Mark visible **yes** if the claimed opening or separated parts can be seen at the citation, **no** for an unsupported claim or missing time, **unclear** for occlusion or ambiguous motion. Mark description helpful **yes** if it identifies a specific visible change and location a reviewer can find within one second, otherwise **no** or **unclear**. Record whether a usable frame was actually delivered in reason. Add reviewer initials and adjudicate disagreements to one row per run. Rebuild the report. The human table counts reviewed defect predictions, both criteria and unresolved cases separately.

The headline compares only defects with successful adaptive, 1 fps and matched decisions. It checks whether identical totals refer to the same catches. Always read the counts and normal false alarms first. Small denominators, selected class mix and single stochastic runs limit any recommendation.

## Interpreting Phoenix cost and latency

The original Phoenix pricing catalog lacked a GPT-6.3 Astra match. The tables here use returned usage at standard rates. Phoenix can show blank costs when model pricing is missing. The original presenter also checked those estimates with Phoenix’s calculator on a separate local snapshot using historical cache counts. The snapshot is private.

For matched uniform, the 30 recorded decisions cost an estimated $7.86 in total and took a median of 7.43 seconds per clip.

## Companion materials

The [README](../README.md) is the complete cookbook. The [executed notebook](../cookbook.ipynb) reads saved data without credentials. To rerun it, use JupyterLab with a Python 3.11 IPython kernel. Run all cells and save.

[Panel walkthrough](PANEL.md) · [Retrospective replay](FOLLOWUP.md) · [AI citation ratings](../panel/armbench-ai-citation-review.csv) · [Phoenix examples](../panel/trace-examples.json) · [AX readback](../panel/ax-check-20261214T080033Z.json)
