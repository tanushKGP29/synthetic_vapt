"""`vapt` CLI.

  vapt doctor                         check binaries, podman, Loop config, Langfuse, queue
  vapt ingest urls.txt [more...]      normalize + dedup URLs into the queue (.txt/.csv/.jsonl[.gz])
  vapt work -c 8                      run 8 workers on this host until the queue is empty
  vapt status                         counts by status
  vapt requeue [--status failed]      put failed (or other) jobs back to pending
  vapt export out.jsonl               one line per finished repo (summary + trace id)
  vapt judge [results dirs]           LLM-grade saved stage outputs + workflows (judge.json, Langfuse scores)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from . import urls
from .config import Settings, langfuse_configured, load_dotenv
from .defensive import SHIM
from .queue import Queue


def cmd_ingest(a: argparse.Namespace, s: Settings) -> int:
    q = Queue(s.queue_url)
    seen = bad = 0
    bad_samples: list[str] = []

    def gen():
        nonlocal seen, bad
        for path in a.files:
            for raw in urls.read_urls(Path(path)):
                if not raw.strip():
                    continue
                seen += 1
                r = urls.parse(raw)
                if r is None:
                    bad += 1
                    if len(bad_samples) < 5:
                        bad_samples.append(raw.strip()[:120])
                    continue
                yield r

    added = q.add_many(gen())
    print(json.dumps({"lines": seen, "unparseable": bad, "new_jobs": added, "queue": q.counts()}, indent=2))
    if bad_samples:
        print("unparseable examples:", *bad_samples, sep="\n  ", file=sys.stderr)
    return 0


def cmd_work(a: argparse.Namespace, s: Settings) -> int:
    from .worker import run

    if a.stages:
        s.stages = tuple(x.strip() for x in a.stages.split(",") if x.strip())
    if a.no_exit:
        os.environ["VAPT_EXIT_WHEN_EMPTY"] = "0"
    run(s, a.concurrency, a.max_jobs)
    return 0


def cmd_status(a: argparse.Namespace, s: Settings) -> int:
    q = Queue(s.queue_url)
    c = q.counts()
    c["total"] = sum(c.values())
    print(json.dumps(c, indent=2))
    return 0


def cmd_requeue(a: argparse.Namespace, s: Settings) -> int:
    print(Queue(s.queue_url).requeue(tuple(a.status)), "job(s) back to pending")
    return 0


def cmd_export(a: argparse.Namespace, s: Settings) -> int:
    q = Queue(s.queue_url)
    host = os.environ.get("LANGFUSE_HOST", "").rstrip("/")
    n = 0
    with open(a.out, "w") as fh:
        for st in a.status:
            for row in q.iter_results(st):
                if host and row.get("trace_id"):
                    row["langfuse_trace_url"] = f"{host}/trace/{row['trace_id']}"
                fh.write(json.dumps(row) + "\n")
                n += 1
    print(f"wrote {n} rows to {a.out}")
    return 0


def cmd_judge(a: argparse.Namespace, s: Settings) -> int:
    """Grade saved results with the LLM judge: writes <stage>/judge.json, updates job.json, scores the Langfuse trace."""
    from concurrent.futures import ThreadPoolExecutor

    from . import judge
    from .tracing import Tracer

    if a.model:
        s.judge_model = a.model
    try:
        client = judge.Client(judge.resolve_endpoint(s), s.judge_timeout, s.judge_max_tokens)
    except judge.JudgeError as e:
        print(f"judge: {e}", file=sys.stderr)
        return 2
    print(f"judge: {client.ep.model} via {client.ep.provider} ({client.ep.base_url})", file=sys.stderr)
    tracer = Tracer(s) if not a.no_langfuse else None

    roots = [Path(p) for p in a.paths] or [s.results_dir]
    jobs = sorted({p.parent for r in roots for p in ([r / "job.json"] if (r / "job.json").is_file() else r.rglob("job.json"))})
    if not jobs:
        print("no results found (looked for job.json under " + ", ".join(map(str, roots)) + ")", file=sys.stderr)
        return 1

    def one(d: Path) -> list[str]:
        job = json.loads((d / "job.json").read_text())
        stages = job.get("stages") or {}
        targets = [(st, d / st, stages.get(st)) for st in ("patch", "audit")
                   if (not a.stage or st in a.stage) and (d / st).is_dir()]
        if a.include_tries:
            targets += [(p.name.split(".")[0], p, None) for p in sorted(d.glob("*.try*"))
                        if p.is_dir() and (not a.stage or p.name.split(".")[0] in a.stage)]
        lines = []
        for st, sd, summary in targets:
            if (sd / "judge.json").is_file() and not a.force:
                j = json.loads((sd / "judge.json").read_text())
                lines.append(_judge_line(job, sd.name, j, "cached"))
                continue
            j = judge.judge_stage(client, sd, st, summary, s.judge_max_chars)
            if summary is not None:
                summary["judge"] = judge.short(j)
            if tracer:
                judge.record(tracer, job.get("trace_id"), sd.name.replace(".", "_"), j)
            lines.append(_judge_line(job, sd.name, j))
        (d / "job.json").write_text(json.dumps(job, indent=2, default=str))
        return lines

    with ThreadPoolExecutor(max(1, a.concurrency)) as ex:
        for lines in ex.map(one, jobs):
            for line in lines:
                print(line, flush=True)
    if tracer:
        tracer.flush()
    return 0


def _judge_line(job: dict, stage: str, j: dict, note: str = "") -> str:
    if j.get("error"):
        return f"{job.get('repo', '?'):40} {stage:11} ERROR  {j['error'][:120]}"
    return (f"{job.get('repo', '?'):40} {stage:11} {str(j.get('verdict')).upper():7} overall={j.get('overall')} "
            f"{'(' + note + ') ' if note else ''}{(j.get('summary') or '')[:140]}")


def cmd_doctor(a: argparse.Namespace, s: Settings) -> int:
    ok = True

    def check(name: str, good: bool, detail: str = "") -> None:
        nonlocal ok
        ok &= good
        print(f"  [{'ok' if good else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    def version(bin_: str) -> tuple[bool, str]:
        try:
            r = subprocess.run([bin_, "--version"], capture_output=True, text=True, timeout=20)
            return r.returncode == 0, (r.stdout or r.stderr).strip().splitlines()[0] if (r.stdout or r.stderr) else ""
        except (OSError, subprocess.TimeoutExpired) as e:
            return False, str(e)

    print("binaries")
    check("loop-defensive", *version(s.defensive_bin))
    check("loop", *version(s.loop_bin))
    try:
        loop_help = subprocess.run([s.loop_bin, "--help"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        loop_help = ""
    check("loop has --trace-session/--trace-parent (telemetry build)", "--trace-session" in loop_help,
          "" if "--trace-session" in loop_help else "build loop from feat/defensive-rust: cargo build --release -p loop-cli")
    check("loop has --no-web (needed by loop-defensive headless)", "--no-web" in loop_help)
    check("trace shim executable", os.access(SHIM, os.X_OK), str(SHIM))
    check("git", shutil.which("git") is not None)
    pod = subprocess.run(["podman", "info", "--format", "{{.Host.Security.Rootless}}"], capture_output=True, text=True) if shutil.which("podman") else None
    check("rootless podman", bool(pod and pod.returncode == 0 and pod.stdout.strip() == "true"), (pod.stdout or pod.stderr).strip()[:200] if pod else "podman not found")

    print("loop config")
    check("agent dir", s.loop_agent_dir.is_dir(), str(s.loop_agent_dir))
    settings_json = s.loop_agent_dir / "settings.json"
    check("settings.json", settings_json.is_file())
    if settings_json.is_file():
        cfg = json.loads(settings_json.read_text() or "{}")
        print(f"         model={s.model or cfg.get('defaultModel') or 'GLM-5.3 (loop-defensive default)'} "
              f"provider={s.provider or cfg.get('defaultProvider') or 'soket (loop-defensive default)'}")
    check("auth.json (or provider keys in env)", (s.loop_agent_dir / "auth.json").is_file() or any(
        os.environ.get(k) for k in ("SOKET_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY")))

    print("judge")
    if s.judge:
        from . import judge

        try:
            ep = judge.resolve_endpoint(s)
            check("endpoint", True, f"{ep.model} via {ep.provider} ({ep.base_url})")
        except judge.JudgeError as e:
            check("endpoint", False, str(e))
    else:
        print("  [--] disabled (VAPT_JUDGE=0)")

    print("langfuse")
    if langfuse_configured():
        try:
            from langfuse import Langfuse

            check("auth", bool(Langfuse().auth_check()), os.environ["LANGFUSE_HOST"])
        except Exception as e:  # noqa: BLE001
            check("auth", False, str(e)[:200])
    else:
        check("LANGFUSE_HOST/PUBLIC_KEY/SECRET_KEY set", False, "traces will NOT be captured")

    print("queue")
    try:
        check("reachable", True, json.dumps(Queue(s.queue_url).counts()))
    except Exception as e:  # noqa: BLE001
        check("reachable", False, str(e)[:200])
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    ap = argparse.ArgumentParser(prog="vapt", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="add URLs to the queue")
    p.add_argument("files", nargs="+")
    p.set_defaults(fn=cmd_ingest)

    p = sub.add_parser("work", help="process jobs")
    p.add_argument("-c", "--concurrency", type=int, default=int(os.environ.get("VAPT_CONCURRENCY", "2")))
    p.add_argument("--max-jobs", type=int, default=None, help="per worker, then exit")
    p.add_argument("--stages", default=None, help="override VAPT_STAGES, e.g. 'audit'")
    p.add_argument("--no-exit", action="store_true", help="keep polling when the queue is empty")
    p.set_defaults(fn=cmd_work)

    p = sub.add_parser("status")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("requeue")
    p.add_argument("--status", nargs="+", default=["failed"])
    p.set_defaults(fn=cmd_requeue)

    p = sub.add_parser("export")
    p.add_argument("out")
    p.add_argument("--status", nargs="+", default=["done"])
    p.set_defaults(fn=cmd_export)

    p = sub.add_parser("judge", help="grade saved results with the LLM judge")
    p.add_argument("paths", nargs="*", help="results dirs (default: all under data/results)")
    p.add_argument("--stage", nargs="+", choices=["patch", "audit"], default=None)
    p.add_argument("--include-tries", action="store_true", help="also grade <stage>.tryN dirs killed by model errors")
    p.add_argument("--force", action="store_true", help="re-grade stages that already have judge.json")
    p.add_argument("--model", default=None, help="judge model (default: VAPT_JUDGE_MODEL, else the agent's model)")
    p.add_argument("-c", "--concurrency", type=int, default=2)
    p.add_argument("--no-langfuse", action="store_true")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("doctor")
    p.set_defaults(fn=cmd_doctor)

    a = ap.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if a.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(threadName)s %(message)s",
    )
    return a.fn(a, Settings())


if __name__ == "__main__":
    sys.exit(main())
