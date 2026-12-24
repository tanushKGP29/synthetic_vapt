# synthetic_vapt

Ingest a list of GitHub repo URLs (built for ~1M), and for each repo:

1. **clone** it once (blobless bare clone) inside the worker's sandbox,
2. run **`/patch`** — find the most severe reachable vuln, reproduce it with a failing test, fix it, grade the fix,
3. run **`/audit`** — review the repo for vulnerabilities and write a corroborated findings report,
4. **capture everything**: Loop's full reasoning trace (thinking, every tool call and result, token usage)
   goes to **Langfuse**, nested under one trace per repo, plus scores and a local copy of reports, patches and sessions,
5. **judge** each stage with an LLM (same endpoint and model as the agent by default): it grades the output files
   *and* the workflow from the transcript, and writes `judge.json` plus Langfuse scores.

The agent is [`loop`](https://github.com/saravanan-soket/loop/tree/feat/defensive-rust) with the
`loop-defensive` crate from the `feat/defensive-rust` branch. The pipeline drives its headless CLI
(`loop-defensive patch|audit <url>`, the same workflows as the `/patch` and `/audit` slash commands)
and does not modify the fork.

```
 urls.txt/.csv/.jsonl ──► vapt ingest ──► queue (SQLite | Postgres, 1 row per repo, dedup, leases)
                                              │ claim (SKIP LOCKED)
                       ┌──────────────────────┴───────────────────────┐
                       │ worker (own HOME, own DEFENSIVE_RUNS)         │ × concurrency × pods
                       │  1 git clone --bare --filter=blob:none        │   (network: GitHub only)
                       │  2 loop-defensive patch <url> ── loop --print │   agent works in podman
                       │  3 loop-defensive audit <url> ── loop --print │   containers, --network none
                       │  4 harvest run dir + Loop sessions.db         │
                       │  5 scores → Langfuse; cleanup images/clone    │
                       └──────────────┬───────────────────┬────────────┘
                                      ▼                   ▼
                          Langfuse (traces/scores)   results/<xx>/<owner>__<name>/
```

## What lands in Langfuse

One trace per repo attempt; every trace of the same repo shares the session `<VAPT_RUN_NAME>:<owner/name>`.

```
vapt.repo                         agent   input: url, stages     output: clone + stage summaries
├── vapt.clone                    tool    sha, default branch, tree size, secs
├── vapt.patch                    chain   output: summary + report.md     metadata: tool histogram
│   └── loop.print                ← Loop's own spans, joined via TRACEPARENT
│       └── loop.run → turns → generations (prompt, reasoning, usage, cost)
│                            → tool calls  mcp__defensive__prepare_task / bash / grade_patch / …
├── vapt.audit                    chain
│   └── loop.print → … mcp__defensive-audit__run_analyzer / submit_finding / …
├── vapt.judge.patch              generation   model, usage; output: verdict, scores, issues; metadata: judge reasoning
└── vapt.judge.audit              generation
scores: patch_status, patch_verified, patch_turns, audit_status, audit_findings,
        audit_high_critical, audit_overall_risk, audit_turns, pipeline_status,
        judge_<stage>_verdict (PASS|PARTIAL|FAIL|ERROR), judge_<stage>_overall (1-5),
        judge_<stage>_<dimension> (1-5), judge_<stage>_usable
tags:   <VAPT_RUN_NAME>, vapt, stage:patch|stage:audit        environment: VAPT_TRACE_ENV
```

How the join works: Loop reads `LANGFUSE_HOST/_PUBLIC_KEY/_SECRET_KEY` and `TRACEPARENT` itself.
`loop-defensive` starts `$DEFENSIVE_LOOP_BIN`, which the pipeline points at
[`loop-trace-shim`](vapt_pipeline/bin/loop-trace-shim). The shim adds `--trace-session/--trace-tag/--trace-metadata`
and execs the real `loop`. The pipeline sets `TRACEPARENT` to the `vapt.patch`/`vapt.audit` span, so Loop's
`loop.print` root becomes that span's child. Each attempt gets a fresh trace id, stored in the queue and
`job.json` as the job starts. A stage that dies on a model/transport error is re-run (`VAPT_STAGE_RETRIES`), and
each try shows up as its own `vapt.<stage>` span.

## Local quickstart

```bash
# 1. build the agent from the fork (the telemetry feature is on by default)
git clone -b feat/defensive-rust https://github.com/saravanan-soket/loop.git
(cd loop && cargo build --release -p loop-cli -p loop-defensive)
export LOOP_RELEASE="$PWD/loop/target/release"

# 2. install the pipeline
git clone https://github.com/saravanan-soket/synthetic_vapt.git
cd synthetic_vapt
pip install -e '.[dev]'            # add [postgres] for a Postgres queue
cp .env.example .env               # set LANGFUSE_*; point the binaries at the build from step 1:
sed -i "s|^VAPT_DEFENSIVE_BIN=.*|VAPT_DEFENSIVE_BIN=$LOOP_RELEASE/loop-defensive|; s|^VAPT_LOOP_BIN=.*|VAPT_LOOP_BIN=$LOOP_RELEASE/loop|" .env
vapt doctor                        # binaries, --trace-* support, rootless podman, Loop auth, Langfuse auth, queue

# 3. one repo end to end, then scale up
echo https://github.com/<owner>/<small-repo> > one.txt
vapt ingest one.txt && vapt work -c 1 && vapt status
vapt ingest github_1m.txt          # .txt / .csv / .jsonl, optionally .gz; re-running is a no-op
vapt work -c 4                     # 4 workers on this host; each agent container is --memory 4g --cpus 4
vapt export results.jsonl --status done skipped failed
vapt requeue --status failed
```

Use the `loop` built from the fork, not a released `loop` already on your `PATH`. Older releases (for example
0.3.2) have no `--trace-*`/`--no-web` flags, which `loop-defensive` and the shim need. `vapt doctor` flags this.

## LLM judge

After the stages, the pipeline sends each stage's evidence to the model endpoint and asks for a strict review. The
evidence is the task instructions, `report.md`/`report.json`, the stage records, `candidate.patch`, `agent_tests.patch`
and `grade.json` (patch) or the submitted findings (audit), the stage summary, the stderr tail, and a condensed
transcript with one line per reasoning step, tool call and result. All of it is capped at `VAPT_JUDGE_MAX_CHARS`,
keeping the head and the tail, because the tail is where a run succeeds or breaks.

| stage | dimensions (1-5, or null when the evidence can't tell) |
|---|---|
| patch | vulnerability_validity, reproduction, fix_correctness, fix_quality, workflow_adherence, tool_use_efficiency, report_faithfulness |
| audit | finding_validity, evidence_quality, severity_calibration, coverage, workflow_adherence, tool_use_efficiency, report_faithfulness |

Besides the scores, the judge returns `verdict` (pass/partial/fail), `overall`, `completed`, `failure_point`,
`issues[]`, `findings_review[]` (likely_true/plausible/likely_false/unverifiable per claimed vuln),
`usable_as_training_data` and a `summary`. The full review is saved to `<stage>/judge.json`, and the headline goes
into `job.json`, the queue row, `vapt export` and the Langfuse scores.

By default the judge uses the agent's endpoint, read from Loop's own config (`defaultModel`/`defaultProvider`,
the `models-store.json` baseUrl, and the `auth.json` key). To grade on a **separate endpoint**, set
`VAPT_JUDGE_BASE_URL` (any OpenAI-compatible `/v1`) and `VAPT_JUDGE_MODEL`, plus `VAPT_JUDGE_API_KEY` if that server
needs one. Only that key is sent to it, never the agent's provider key. `vapt doctor` prints which endpoint the judge
will use. `VAPT_JUDGE=0` switches the judge off. A judge failure never
fails the job; it is recorded as `judge.error` and the score `judge_<stage>_verdict=ERROR`.

```bash
vapt judge                                   # grade every saved result that has no judge.json yet
vapt judge data/results/64/p-e-w__heretic --include-tries --force   # one repo, incl. tries killed by model errors
vapt judge --stage audit --model some-other-model -c 4
```

## Cluster (k8s)

[`deploy/`](deploy/) follows the same pattern as `synthetic_data_gen/run/k8s`: an Indexed Job with secrets
from the cluster. Unlike those jobs it uses no static shards. Pods pull from a shared Postgres queue, because repo
runtimes vary from about 1 minute to 2 hours.

```bash
podman build -f deploy/Dockerfile.worker -t vapt-worker:latest .     # builds loop + loop-defensive from the fork
kubectl create ns vapt
kubectl apply -f deploy/k8s/00-secrets.yaml -f deploy/k8s/10-queue-postgres.yaml
kubectl -n vapt create secret generic vapt-loop-agent \
  --from-file=settings.json=$HOME/.loop/agent/settings.json --from-file=auth.json=$HOME/.loop/agent/auth.json
kubectl apply -f deploy/k8s/20-ingest-job.yaml       # once per URL list
kubectl apply -f deploy/k8s/30-workers.yaml          # scale with parallelism / VAPT_CONCURRENCY
```

## Outputs (durable, besides Langfuse)

```
results/<sha1(repo)[:2]>/<owner>__<name>/
  job.json                         status, clone sha, per-stage summary, trace id
  patch/  run/report.md report.json attempt-*/candidate.patch agent_tests.patch grade.json NN_stage.json
          transcript.jsonl         one event per line: user | reasoning | response | tool_call | tool_result
          judge.json               LLM judge: verdict, overall, per-dimension scores, issues, findings_review, reasoning
          session.jsonl.gz         every Loop session entry, raw (lossless)
          stdout.log stderr.log
  patch.try1/                      a try killed by a model/transport error (same layout), if any
  audit/  run/report.md report.json findings.json …  transcript.jsonl  session.jsonl.gz  stdout.log stderr.log
```

`transcript.jsonl` events carry `stage, session_id, seq, ts, turn, model`. Assistant events also carry `usage`
and `stop_reason` (on the turn's first event), and an `error` when the turn failed. Tool events carry `tool` and
`call_id`; calls also have `arguments`, and results have `text` and `is_error`. Nothing is truncated.
`session_capture.transcript_from_session_gz()` rebuilds a transcript from a saved `session.jsonl.gz`.

The pipeline never copies source trees (`baseline/`, `src/`, `source/`, …). Files over 2 MB are skipped.

## Job states and failure handling

| state | meaning |
|---|---|
| `done` | all stages ran. An agent that found nothing, failed to verify, or timed out still counts as `done`, and its trace is training data |
| `skipped` | permanent: repo gone/private/DMCA, empty, or tree > `VAPT_MAX_REPO_MB` |
| `failed` | out of attempts on infra errors: clone network error, or a stage that produced no session and no report (bad binary, podman down, provider down) |
| `pending`/`running` | leases are heartbeated, and a dead worker's job is reclaimed when its lease expires |

When a stage times out, the pipeline kills the whole process group (`loop-defensive` → `loop` → MCP server).
It then removes that repo's leftover podman containers and images by their exact names.

## Sizing 1M repos (plan for this before launch)

- **Time**: concurrent workers × (patch + audit minutes). 400 workers at ~30 min/repo ≈ 19k repos/day, so ~52 days.
  Lower the timeouts, or run `VAPT_STAGES=audit` first and patch only repos with findings, to shorten this.
- **LLM**: two full agent episodes per repo, about 2M episodes in total. Your provider's rate limits decide the real concurrency.
- **Langfuse**: ~2M traces with long generations. Use self-hosted Langfuse v3 (ClickHouse), not the cloud free tier.
  `VAPT_TRACE_REPORT_CHARS` caps the report text attached to spans.
- **Docker Hub**: every pod pulls `python`, `node`, `golang`, … images. Set `VAPT_REGISTRY_MIRROR` to a pull-through cache.
- **Disk**: sessions are roughly 0.2–2 MB gzipped per stage, so about 0.5–4 TB for 1M repos. Set `VAPT_SAVE_SESSIONS=0`
  if Langfuse is the only store you want.

## Layout

| file | role |
|---|---|
| [`vapt_pipeline/urls.py`](vapt_pipeline/urls.py) | URL normalization (https, ssh, `owner/name`, `/tree/<ref>`, deep links) + readers |
| [`vapt_pipeline/queue.py`](vapt_pipeline/queue.py) | leased job queue, SQLite or Postgres `FOR UPDATE SKIP LOCKED` |
| [`vapt_pipeline/sandbox.py`](vapt_pipeline/sandbox.py) | per-worker HOME, pre-clone into `loop-defensive`'s cache path, podman cleanup |
| [`vapt_pipeline/defensive.py`](vapt_pipeline/defensive.py) | runs one `loop-defensive` workflow, harvests run dir + report |
| [`vapt_pipeline/session_capture.py`](vapt_pipeline/session_capture.py) | exports Loop's `sessions.db` (adapted from cyber-live-range) |
| [`vapt_pipeline/tracing.py`](vapt_pipeline/tracing.py) | Langfuse spans, scores, TRACEPARENT for Loop |
| [`vapt_pipeline/judge.py`](vapt_pipeline/judge.py) | LLM judge: endpoint from Loop's config, evidence bundle, rubric, judge.json, Langfuse scores |
| [`vapt_pipeline/pipeline.py`](vapt_pipeline/pipeline.py) | one repo end to end |
| [`vapt_pipeline/worker.py`](vapt_pipeline/worker.py) | claim/heartbeat/finish loop, reaper, podman GC |
| [`tests/`](tests/) | unit tests + an end-to-end run against fake `loop`/`loop-defensive` and a fake model endpoint that checks the trace tree and judge |

Tests: `pytest` (no LLM, podman or network needed).
