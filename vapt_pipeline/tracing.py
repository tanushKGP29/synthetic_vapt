"""Langfuse: one trace per repo attempt, Loop's own traces nested inside it.

    vapt.repo                      (pipeline, agent)      session = <run>:<owner/name>
    ├── vapt.clone                 (pipeline, tool)       sha, size, secs
    ├── vapt.patch                 (pipeline, chain)      output = summary + report.md
    │   └── loop.print             (Loop, via TRACEPARENT)
    │       └── loop.run → turns → generations (prompt, reasoning, usage) + tool calls (mcp__defensive__*)
    └── vapt.audit                 (pipeline, chain)
        └── loop.print → ...       (mcp__defensive-audit__*)
    scores: patch_status, patch_verified, audit_findings, audit_high_critical, audit_overall_risk, pipeline_status

Loop exports its spans itself (it reads LANGFUSE_HOST / _PUBLIC_KEY / _SECRET_KEY and TRACEPARENT);
the shim adds --trace-session/--trace-tag/--trace-metadata so Loop's spans carry the same labels.
"""
from __future__ import annotations

import contextlib
import os
import uuid
from typing import Any, Iterator

from .config import Settings, langfuse_configured
from .urls import Repo

REPORT_CHARS = int(os.environ.get("VAPT_TRACE_REPORT_CHARS", "20000"))


class Tracer:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.enabled = langfuse_configured()
        self.lf = None
        if self.enabled:
            from langfuse import Langfuse

            self.lf = Langfuse(environment=settings.trace_env, release=_release())

    def trace_id_for(self, repo: Repo, attempt: int) -> str | None:
        """Fresh per attempt (a requeued job restarts at attempt 1, so a seed on attempt would merge traces).
        The id is written to the queue and job.json when the job starts."""
        if not self.lf:
            return None
        from langfuse import Langfuse

        return Langfuse.create_trace_id(seed=f"{self.settings.run_name}:{repo.key}:{attempt}:{uuid.uuid4()}")

    def session_id(self, repo: Repo) -> str:
        return f"{self.settings.run_name}:{repo.key}"[:200]

    @contextlib.contextmanager
    def repo(self, repo: Repo, job_id: int, attempt: int, worker: str, trace_id: str | None) -> Iterator["Span"]:
        if not self.lf or not trace_id:
            yield Span(None)
            return
        from langfuse import propagate_attributes

        with self.lf.start_as_current_observation(
            trace_context={"trace_id": trace_id},
            name="vapt.repo",
            as_type="agent",
            input={"url": repo.url, "ref": repo.ref, "stages": list(self.settings.stages)},
            metadata={"job_id": job_id, "attempt": attempt, "worker": worker},
        ) as root, propagate_attributes(
            session_id=self.session_id(repo),
            trace_name="vapt.repo",
            tags=[self.settings.run_name, "vapt"],
            metadata={"repo": repo.key[:200], "job_id": str(job_id), "attempt": str(attempt)},
        ):
            yield Span(root)

    @contextlib.contextmanager
    def child(self, name: str, as_type: str = "span", **kw: Any) -> Iterator["Span"]:
        if not self.lf:
            yield Span(None)
            return
        with self.lf.start_as_current_observation(name=name, as_type=as_type, **kw) as obs:
            yield Span(obs)

    def score(self, trace_id: str | None, name: str, value: Any, data_type: str, comment: str | None = None) -> None:
        if not self.lf or not trace_id or value is None:
            return
        self.lf.create_score(trace_id=trace_id, name=name, value=value, data_type=data_type, comment=comment)

    def flush(self) -> None:
        if self.lf:
            self.lf.flush()

    def shutdown(self) -> None:
        if self.lf:
            self.lf.shutdown()


class Span:
    def __init__(self, obs: Any):
        self.obs = obs

    def update(self, **kw: Any) -> None:
        if self.obs:
            self.obs.update(**kw)

    def error(self, msg: str) -> None:
        self.update(level="ERROR", status_message=msg[:1000])


def current_traceparent() -> str | None:
    """W3C traceparent of the active span, for Loop's TRACEPARENT env var."""
    try:
        from opentelemetry import trace
    except ImportError:
        return None
    ctx = trace.get_current_span().get_span_context()
    if not ctx.is_valid:
        return None
    return f"00-{ctx.trace_id:032x}-{ctx.span_id:016x}-01"


def loop_trace_env(tracer: Tracer, repo: Repo, stage: str, job_id: int, commit: str | None) -> dict[str, str]:
    """Env for the shim + Loop so its trace joins ours."""
    env = {
        "VAPT_TRACE_SESSION": tracer.session_id(repo),
        "VAPT_TRACE_ENV": tracer.settings.trace_env,
        "VAPT_TRACE_TAGS": "\n".join([tracer.settings.run_name, "vapt", f"stage:{stage}"]),
        "VAPT_TRACE_METADATA": "\n".join(
            f"{k}={v}" for k, v in {"repo": repo.key, "stage": stage, "job_id": job_id, "commit": commit or ""}.items()
        ),
    }
    tp = current_traceparent()
    if tp:
        env["TRACEPARENT"] = tp
    return env


def truncate(text: str, n: int = REPORT_CHARS) -> str:
    return text if len(text) <= n else text[:n] + f"\n…[+{len(text) - n} chars; full report in results dir]"


def _release() -> str:
    from . import __version__

    return f"vapt-pipeline/{__version__}"
