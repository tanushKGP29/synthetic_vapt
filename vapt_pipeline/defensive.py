"""Run one loop-defensive headless workflow (`patch` or `audit`) and collect what it produced."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import session_capture
from .config import Settings
from .sandbox import WorkerSandbox, kill_group
from .urls import Repo

SHIM = Path(__file__).parent / "bin" / "loop-trace-shim"
# Loop ends itself this long before loop-defensive would kill it, so its session and trace are saved.
BUDGET_GRACE_S = 120
TRACE_ID_RE = re.compile(r"^loop-trace-id: ([0-9a-f]{32})\s*$", re.M)
MODEL_ERROR_RE = re.compile(
    r"timed out waiting for model|sse error|transport error|error decoding response|connection (reset|closed|refused)"
    r"|\b(429|500|502|503|504)\b|rate limit|overloaded|generation_budget timeout",
    re.I,
)

# Where each workflow writes: $DEFENSIVE_RUNS/<subdir>/<slug>/<run_id>/
RUN_SUBDIR = {"patch": "repo", "audit": "audit"}
# Never copy source trees out of a run dir; only reports, patches, grades.
SKIP_DIRS = {"baseline", "source", "src", "workspace", "work", "node_modules", ".git", "vendor", "target", "hidden"}
KEEP_SUFFIXES = {".md", ".json", ".jsonl", ".patch", ".diff", ".txt", ".log", ".sarif"}


@dataclass
class StageResult:
    stage: str
    exit_code: int | None
    timed_out: bool
    secs: float
    loop_trace_id: str | None
    run_dir: Path | None
    report: dict = field(default_factory=dict)
    session: dict = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    stdout_tail: str = ""
    stderr_tail: str = ""

    @property
    def ok(self) -> bool:
        return not self.timed_out and self.exit_code == 0 and bool(self.report)

    @property
    def error(self) -> str | None:
        """Loop's own last error line, e.g. `loop: timed out waiting for model response (60s); ...`."""
        lines = [l for l in self.stderr_tail.splitlines() if l.startswith("loop: ")]
        return lines[-1][6:].strip() if lines else None

    @property
    def model_error(self) -> bool:
        """The episode died on the model endpoint, not on the agent's work: worth re-running."""
        if self.ok or self.timed_out or self.report.get("findings") or (self.report.get("best") or {}):
            return False
        return bool(self.error and MODEL_ERROR_RE.search(self.error))

    def summary(self) -> dict:
        r = self.report
        out = {
            "stage": self.stage, "ok": self.ok, "exit_code": self.exit_code, "timed_out": self.timed_out,
            "error": self.error, "model_error": self.model_error,
            "secs": round(self.secs, 1), "loop_trace_id": self.loop_trace_id,
            "session": {k: v for k, v in self.session.items() if k != "tools"},
            "artifacts": self.artifacts,
        }
        out["commit"] = r.get("commit")
        if self.stage == "patch":
            # report.json: {label, commit, language, lifecycle, best: {final_status, ...}, stages: [...]}
            out["lifecycle"] = r.get("lifecycle")
            out["language"] = r.get("language")
            out["final_status"] = (r.get("best") or {}).get("final_status")
            out["verified"] = out["final_status"] == "PATCH_VERIFIED"
        else:
            # report.json: {url, run_id, status, findings: {total_submitted, reported, dropped_uncited, by_severity, by_confidence}}
            f = r.get("findings") if isinstance(r.get("findings"), dict) else {}
            out["status"] = r.get("status")
            out["findings_reported"] = f.get("reported")
            out["findings_submitted"] = f.get("total_submitted")
            out["dropped_uncited"] = f.get("dropped_uncited")
            out["by_severity"] = f.get("by_severity")
            out["by_confidence"] = f.get("by_confidence")
            out["overall_risk"] = (self.findings.get("overview") or {}).get("overall_risk")
            out["commit"] = self.findings.get("commit")  # audit's report.json has no commit; findings.json does
        return out

    @property
    def findings(self) -> dict:
        return self.report.get("_findings_json") or {}


def run_stage(
    stage: str,
    repo: Repo,
    sandbox: WorkerSandbox,
    job_dir: Path,
    results_dir: Path,
    settings: Settings,
    trace_env: dict[str, str],
) -> StageResult:
    """`loop-defensive <stage> <url>` with the trace shim, then harvest the run dir and Loop session."""
    assert stage in RUN_SUBDIR
    if not os.access(SHIM, os.X_OK):  # pip installs package data without the exec bit
        SHIM.chmod(0o755)
    out_dir = results_dir / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    argv = [settings.defensive_bin, stage, repo.url, "--timeout", str(settings.stage_timeout(stage))]
    if settings.model:
        argv += ["--model", settings.model]
    if settings.provider:
        argv += ["--provider", settings.provider]

    env = sandbox.env(job_dir, {
        "DEFENSIVE_LOOP_BIN": str(SHIM),
        "VAPT_REAL_LOOP_BIN": settings.loop_bin,
        "VAPT_RUN_BUDGET_MS": str(run_budget_ms(settings.stage_timeout(stage))),
        **({"VAPT_PROVIDER": settings.provider} if settings.provider else {}),
        **trace_env,
    })
    cache_loop = sandbox.cache / "loop"
    earlier_dbs = set(session_capture.find_dbs(cache_loop, since=0))
    t0 = time.time()
    stdout_p, stderr_p = out_dir / "stdout.log", out_dir / "stderr.log"
    timed_out = False
    with open(stdout_p, "w") as so, open(stderr_p, "w") as se:
        proc = subprocess.Popen(argv, env=env, cwd=job_dir, stdout=so, stderr=se, start_new_session=True)
        try:
            # loop-defensive enforces --timeout itself; this is the backstop (+120s for grading/teardown).
            code = proc.wait(timeout=settings.stage_timeout(stage) + 120)
        except subprocess.TimeoutExpired:
            timed_out = True
            kill_group(proc)
            code = proc.returncode
    secs = time.time() - t0
    stdout, stderr = stdout_p.read_text(errors="replace"), stderr_p.read_text(errors="replace")
    if "timed out after" in stderr or "run_budget timeout after" in stderr:
        timed_out = True
    m = TRACE_ID_RE.findall(stderr)

    run_dir = latest_run_dir(job_dir / "runs" / RUN_SUBDIR[stage])
    report: dict = {}
    artifacts: list[str] = []
    if run_dir:
        report = _load_json(run_dir / "report.json")
        if stage == "audit" and (run_dir / "findings.json").is_file():
            report["_findings_json"] = _load_json(run_dir / "findings.json")
        artifacts = copy_artifacts(run_dir, out_dir / "run", settings.max_artifact_bytes)

    session = session_capture.export(
        cache_loop, since=t0,
        out=(out_dir / "session.jsonl.gz") if settings.save_sessions else None,
        transcript=(out_dir / "transcript.jsonl") if settings.save_sessions else None,
        stage=stage,
        exclude=earlier_dbs,
    )
    return StageResult(
        stage=stage, exit_code=code, timed_out=timed_out, secs=secs, loop_trace_id=m[-1] if m else None,
        run_dir=run_dir, report=report, session=session, artifacts=artifacts,
        stdout_tail=stdout[-4000:], stderr_tail=stderr[-4000:],
    )


def run_budget_ms(stage_timeout: int) -> int:
    """Loop's own time budget for a stage; at least 80% of it, for very short timeouts."""
    return int(max(stage_timeout - BUDGET_GRACE_S, stage_timeout * 0.8) * 1000)


def latest_run_dir(base: Path) -> Path | None:
    """`<base>/<slug>/latest` -> run dir (one repo per job, so one slug)."""
    if not base.is_dir():
        return None
    cands = [p / "latest" for p in base.iterdir() if (p / "latest").exists()]
    if not cands:
        cands = [d for p in base.iterdir() if p.is_dir() for d in p.iterdir() if d.is_dir()]
    if not cands:
        return None
    best = max(cands, key=lambda p: p.stat().st_mtime)
    return best.resolve()


def copy_artifacts(run_dir: Path, dst: Path, max_bytes: int, max_files: int = 400) -> list[str]:
    copied: list[str] = []
    for root, dirs, files in os.walk(run_dir):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for f in sorted(files):
            src = Path(root) / f
            if src.suffix not in KEEP_SUFFIXES or src.is_symlink():
                continue
            try:
                if src.stat().st_size > max_bytes:
                    continue
            except OSError:
                continue
            rel = src.relative_to(run_dir)
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst / rel)
            copied.append(str(rel))
            if len(copied) >= max_files:
                return copied
    return copied


def _load_json(p: Path) -> dict:
    try:
        v = json.loads(p.read_text())
        return v if isinstance(v, dict) else {"items": v}
    except (OSError, json.JSONDecodeError):
        return {}
