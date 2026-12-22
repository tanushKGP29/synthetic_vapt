"""One repo, end to end: clone -> /patch -> /audit -> capture -> scores -> cleanup."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from . import judge
from .config import Settings
from .defensive import StageResult, run_stage
from .queue import Job
from .sandbox import CloneError, WorkerSandbox
from .tracing import Tracer, loop_trace_env, truncate
from .urls import Repo, parse

log = logging.getLogger(__name__)

class Retryable(Exception):
    """Infra failure: put the job back (until attempts run out)."""


@dataclass
class Outcome:
    status: str  # done | skipped
    result: dict


def results_path(settings: Settings, repo: Repo) -> Path:
    shard = hashlib.sha1(repo.key.encode()).hexdigest()[:2]
    return settings.results_dir / shard / f"{repo.owner}__{repo.name}"


def process(job: Job, sandbox: WorkerSandbox, tracer: Tracer, settings: Settings, note=lambda **kw: None) -> Outcome:
    base = parse(job.url)
    if base is None:
        return Outcome("skipped", {"reason": f"unparseable url {job.url!r}"})
    repo = Repo(base.owner, base.name, job.ref or base.ref)
    out = results_path(settings, repo)
    if out.exists():
        shutil.rmtree(out)  # an earlier, failed attempt
    out.mkdir(parents=True)
    job_dir = sandbox.job_dir(job.id)
    shutil.rmtree(job_dir, ignore_errors=True)
    job_dir.mkdir(parents=True)

    result: dict = {
        "repo": repo.key, "url": repo.url, "job_id": job.id, "attempt": job.attempts,
        "worker": sandbox.worker_id, "started_at": time.time(), "results_dir": str(out), "stages": {},
    }
    trace_id = tracer.trace_id_for(repo, job.attempts)
    result["trace_id"] = trace_id
    note(trace_id=trace_id)
    try:
        with tracer.repo(repo, job.id, job.attempts, sandbox.worker_id, trace_id) as root:
            # 1. clone (network) -- once, reused by both workflows
            with tracer.child("vapt.clone", as_type="tool", input={"url": repo.clone_url}) as span:
                try:
                    clone = sandbox.clone(repo, job_dir)
                except CloneError as e:
                    span.error(str(e))
                    root.update(output={"status": "skipped" if e.permanent else "retry", "reason": str(e)})
                    if e.permanent:
                        result["skip_reason"] = str(e)
                        _score_final(tracer, trace_id, "skipped", str(e))
                        return _finish(out, result, "skipped")
                    raise Retryable(str(e)) from e
                span.update(output=clone)
            result["clone"] = clone
            note(commit_sha=clone["sha"])

            # 2..n. the workflows, in order
            for stage in settings.stages:
              for try_no in range(1, settings.stage_retries + 2):
                with tracer.child(
                    f"vapt.{stage}", as_type="chain",
                    input={"command": f"/{stage} {repo.url}", "commit": clone["sha"], "try": try_no},
                ) as span:
                    env = loop_trace_env(tracer, repo, stage, job.id, clone["sha"])
                    sr = run_stage(stage, repo, sandbox, job_dir, out, settings, env)
                    summary = sr.summary()
                    summary["try"] = try_no
                    if sr.model_error and try_no <= settings.stage_retries:
                        # Keep the failed episode (it is still a trace), then run the stage again from scratch.
                        span.update(output={"summary": summary}, level="WARNING",
                                    status_message=f"model error, retrying: {sr.error}"[:1000])
                        tracer.score(trace_id, f"{stage}_model_error", sr.error or "unknown", "CATEGORICAL")
                        _set_aside(out / stage, out / f"{stage}.try{try_no}")
                        shutil.rmtree(job_dir / "runs", ignore_errors=True)
                        shutil.rmtree(sandbox.cache / "loop", ignore_errors=True)
                        continue
                    if summary.get("commit") and summary["commit"] != clone["sha"]:
                        summary["commit_mismatch"] = True  # the workflow re-cloned instead of reusing ours
                    result["stages"][stage] = summary
                    report_md = _read(out / stage / "run" / "report.md")
                    span.update(
                        output={"summary": summary, "report_md": truncate(report_md) if report_md else None},
                        metadata={"tools": sr.session.get("tools"), "stderr_tail": sr.stderr_tail[-1500:]},
                        level="WARNING" if not sr.ok else None,
                    )
                    _score_stage(tracer, trace_id, sr, summary)
                    if _infra_failure(sr):
                        span.error(f"{stage}: no session and no report (exit {sr.exit_code})")
                        raise Retryable(f"{stage} produced nothing: exit={sr.exit_code} stderr={sr.stderr_tail[-600:]}")
                    break

            # n+1. LLM judge over each stage's final output + workflow (never fails the job)
            if settings.judge and result["stages"]:
                run_judges(settings, tracer, trace_id, out, result)

            result["finished_at"] = time.time()
            root.update(output={k: v for k, v in result.items() if k in ("clone", "stages")})
            _score_final(tracer, trace_id, "done")
            return _finish(out, result, "done")
    except Retryable:
        # Keep the logs of a failed attempt next to the queue error, drop the rest.
        if out.exists() and not any(out.rglob("*.log")):
            shutil.rmtree(out, ignore_errors=True)
        raise
    finally:
        sandbox.cleanup(repo, job_dir)
        tracer.flush()


def run_judges(settings: Settings, tracer: Tracer, trace_id: str | None, out: Path, result: dict) -> None:
    """Grade every stage in result["stages"]; summaries go into the stage summary, details into <stage>/judge.json."""
    try:
        client = judge.Client(judge.resolve_endpoint(settings), settings.judge_timeout, settings.judge_max_tokens)
    except judge.JudgeError as e:
        log.warning("judge disabled for %s: %s", result.get("repo"), e)
        for s in result["stages"].values():
            s["judge"] = {"error": str(e)}
        return
    for stage, summary in result["stages"].items():
        j = judge.judge_stage(client, out / stage, stage, summary, settings.judge_max_chars)
        summary["judge"] = judge.short(j)
        judge.record(tracer, trace_id, stage, j)


def _infra_failure(sr: StageResult) -> bool:
    """Nothing happened at all: Loop never ran a turn and no report was written (bad binary, podman down, provider down)."""
    return not sr.report and not sr.session.get("turns") and not sr.timed_out


def _set_aside(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    if src.exists():
        src.rename(dst)


def _score_stage(tracer: Tracer, trace_id: str | None, sr: StageResult, s: dict) -> None:
    missing = "TIMEOUT" if sr.timed_out else ("MODEL_ERROR" if sr.model_error else "NO_REPORT")
    if sr.stage == "patch":
        tracer.score(trace_id, "patch_status", s.get("final_status") or s.get("lifecycle") or missing, "CATEGORICAL",
                     comment=sr.error)
        tracer.score(trace_id, "patch_verified", 1 if s.get("verified") else 0, "BOOLEAN")
    elif sr.stage == "audit":
        tracer.score(trace_id, "audit_status", s.get("status") or missing, "CATEGORICAL", comment=sr.error)
        if s.get("findings_reported") is not None:
            tracer.score(trace_id, "audit_findings", float(s["findings_reported"]), "NUMERIC")
            sev = {str(k).lower(): v for k, v in (s.get("by_severity") or {}).items()}
            tracer.score(trace_id, "audit_high_critical", float(sev.get("critical", 0) + sev.get("high", 0)), "NUMERIC")
        level, why = overall_risk(s)
        tracer.score(trace_id, "audit_overall_risk", level, "CATEGORICAL", comment=why)
    tracer.score(trace_id, f"{sr.stage}_turns", float(sr.session.get("turns") or 0), "NUMERIC")


RISK_LEVELS = {"none": 0, "informational": 1, "info": 1, "low": 2, "medium": 3, "moderate": 3, "high": 4, "critical": 5}
RISK_NAMES = ("NONE", "INFORMATIONAL", "LOW", "MEDIUM", "HIGH", "CRITICAL")
_LEVEL = "|".join(RISK_LEVELS)
RISK_RE = re.compile(rf"\b({_LEVEL})\b(?:\s*(?:-|–|/|to)\s*({_LEVEL})\b)?", re.I)


def overall_risk(s: dict) -> tuple[str, str]:
    """One risk level for an audit, and where it came from.

    The agent writes its rating as free text ("Low-Medium. The library ..."): take the level it
    opens with, the higher one of a range. Without a rating, use the worst reported finding.
    With neither, say so: an audit that ran out of time has not shown the repo to be safe.
    """
    text = str(s.get("overall_risk") or "").strip()
    m = RISK_RE.search(text)
    if m:
        return RISK_NAMES[max(RISK_LEVELS[g.lower()] for g in m.groups() if g)], f"Agent: {text}"[:1000]
    found = [RISK_LEVELS[str(k).lower()] for k, n in (s.get("by_severity") or {}).items() if n and str(k).lower() in RISK_LEVELS]
    if found:
        return RISK_NAMES[max(found)], "Worst reported finding; the agent gave no overall rating."
    return "NOT_RATED", f"No rating and no findings from the audit. {text}".strip()[:1000]


def _score_final(tracer: Tracer, trace_id: str | None, status: str, comment: str | None = None) -> None:
    tracer.score(trace_id, "pipeline_status", status, "CATEGORICAL", comment=comment)


def _finish(out: Path, result: dict, status: str) -> Outcome:
    result["status"] = status
    (out / "job.json").write_text(json.dumps(result, indent=2, default=str))
    return Outcome(status, result)


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""
