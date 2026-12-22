"""End to end with fake loop / loop-defensive binaries: queue -> clone -> patch -> audit -> capture -> Langfuse spans.

No LLM, no podman, no network: GitHub URLs are rewritten to a local repo via git's url.insteadOf.
Langfuse spans go to an in-memory OTel exporter so we can check the trace tree and TRACEPARENT nesting.
"""
import gzip
import json
import os
import re
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from vapt_pipeline import tracing, urls
from vapt_pipeline.config import Settings
from vapt_pipeline.pipeline import overall_risk, process, results_path
from vapt_pipeline.queue import Queue
from vapt_pipeline.sandbox import WorkerSandbox

FAKES = Path(__file__).parent / "fakes"


@pytest.fixture
def origin(tmp_path: Path) -> Path:
    """A local 'github.com/acme/widget' with one commit."""
    src = tmp_path / "gh" / "acme" / "widget.git"  # Repo.clone_url ends in .git
    src.mkdir(parents=True)
    run = lambda *a: subprocess.run(a, cwd=src, check=True, capture_output=True)
    run("git", "init", "-q", "-b", "main")
    (src / "app.py").write_text("import os\nos.system(input())\n")
    run("git", "add", ".")
    run("git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "init")
    return tmp_path / "gh"


def _settings(tmp_path: Path, monkeypatch) -> Settings:
    for f in FAKES.iterdir():
        f.chmod(0o755)
    monkeypatch.setenv("FAKE_LOOP_RECORD", str(tmp_path / "loop_calls.jsonl"))
    s = Settings(
        queue_url=f"sqlite:///{tmp_path}/q.db", data_dir=tmp_path / "data",
        defensive_bin=str(FAKES / "loop-defensive"), loop_bin=str(FAKES / "loop"),
        loop_agent_dir=tmp_path / "loopcfg", run_name="test-run",
    )
    return s


def _sandbox(s: Settings, origin: Path) -> WorkerSandbox:
    sb = WorkerSandbox("host-w00", s)
    sb.home.mkdir(parents=True)
    (sb.home / ".gitconfig").write_text(f'[url "file://{origin}/"]\n\tinsteadOf = https://github.com/\n[protocol "file"]\n\tallow = always\n')
    sb.prepare()
    return sb


def test_e2e_without_langfuse(tmp_path, origin, monkeypatch):
    for k in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = _settings(tmp_path, monkeypatch)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("https://github.com/acme/widget")])
    job = q.claim("host-w00", 100)
    sb = _sandbox(s, origin)

    tracer = tracing.Tracer(s)
    assert not tracer.enabled
    out = process(job, sb, tracer, s, note=lambda **kw: q.note(job.id, **kw))
    q.finish(job.id, "host-w00", out.status, out.result)

    assert out.status == "done", out.result
    st = out.result["stages"]
    assert st["patch"]["final_status"] == "PATCH_VERIFIED" and st["patch"]["verified"] is True
    assert st["audit"]["findings_reported"] == 2 and st["audit"]["overall_risk"] == "high"
    assert st["patch"]["session"]["turns"] == 2 and st["patch"]["loop_trace_id"] == "ab" * 16
    assert st["patch"]["commit"] == out.result["clone"]["sha"] == st["audit"]["commit"]

    res = results_path(s, urls.parse("acme/widget"))
    assert json.loads((res / "job.json").read_text())["status"] == "done"
    assert (res / "patch/run/attempt-1/candidate.patch").is_file()
    assert (res / "audit/run/findings.json").is_file()
    assert not list(res.rglob("baseline")), "source trees must not be copied"
    lines = gzip.open(res / "patch/session.jsonl.gz", "rt").read().splitlines()
    assert len(lines) == 4 and json.loads(lines[1])["entry"]["message"]["content"][0]["type"] == "thinking"
    ev = [json.loads(l) for l in (res / "patch/transcript.jsonl").read_text().splitlines()]
    assert [e["type"] for e in ev] == ["user", "reasoning", "tool_call", "tool_result", "response"]
    assert ev[1]["text"] == "plan the audit" and ev[1]["usage"]["input"] == 100 and ev[1]["stage"] == "patch"
    assert ev[2]["tool"] == "mcp__defensive__prepare_task" and ev[3]["call_id"] is None and ev[4]["turn"] == 2

    # shim forwarded labels; no Langfuse -> no TRACEPARENT
    calls = [json.loads(l) for l in (tmp_path / "loop_calls.jsonl").read_text().splitlines()]
    a = calls[0]["argv"]
    assert a[a.index("--trace-session") + 1] == "test-run:acme/widget"
    assert "stage:patch" in a and "repo=acme/widget" in a and calls[0]["traceparent"] is None
    # Loop stops itself before the stage timeout, and keeps the rest of its settings
    assert calls[0]["settings"] == {
        "defaultModel": "GLM-5.3", "responseHeaderTimeoutMs": s.response_timeout_ms,
        "timeouts": {"runBudgetMs": (s.patch_timeout - 120) * 1000},
    }
    # cleanup: job dir, clone and Loop configs gone
    assert not sb.job_dir(job.id).exists() and not sb.bare_path(urls.parse("acme/widget")).exists()
    assert not (sb.cache / "loop").exists()
    assert q.counts() == {"done": 1}


def test_out_of_time_keeps_the_session(tmp_path, origin, monkeypatch):
    for k in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FAKE_LOOP_OUT_OF_TIME", "1")
    s = _settings(tmp_path, monkeypatch)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/widget")])
    out = process(q.claim("host-w00", 100), _sandbox(s, origin), tracing.Tracer(s), s)

    assert out.status == "done"
    for stage in ("patch", "audit"):
        st = out.result["stages"][stage]
        assert st["timed_out"] is True and st["ok"] is False and st["session"]["turns"] == 2
        session = results_path(s, urls.parse("acme/widget")) / stage / "session.jsonl.gz"
        assert len(gzip.open(session, "rt").read().splitlines()) == 4


@pytest.mark.parametrize("router_up", [True, False])
def test_model_router(tmp_path, origin, monkeypatch, router_up):
    for k in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)

    class Health(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/healthz" else 404)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Health)
    router = f"http://127.0.0.1:{server.server_port}"
    if router_up:
        threading.Thread(target=server.serve_forever, daemon=True).start()
    else:
        server.server_close()  # nothing listens on the port any more
    monkeypatch.setenv("VAPT_MODEL_ROUTER", router + "/")
    s = _settings(tmp_path, monkeypatch)
    s.provider = "ours"
    s.loop_agent_dir.mkdir()
    shared = json.dumps({"providers": [{"id": "ours", "baseUrl": "http://model/v1"}, {"id": "other", "baseUrl": "http://other/v1"}]})
    for f in ("settings.json", "models.json"):
        (s.loop_agent_dir / f).write_text(shared)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/widget")])
    try:
        assert process(q.claim("host-w00", 100), _sandbox(s, origin), tracing.Tracer(s), s).status == "done"
    finally:
        if router_up:
            server.shutdown()
            server.server_close()

    calls = [json.loads(l) for l in (tmp_path / "loop_calls.jsonl").read_text().splitlines()]
    seen = []
    for c in calls:
        urls_in = [[p["baseUrl"] for p in c[f]["providers"]] for f in ("settings", "models")]
        assert urls_in[0] == urls_in[1] and urls_in[0][1] == "http://other/v1"
        seen.append(urls_in[0][0])
    if router_up:
        assert all(re.fullmatch(re.escape(router) + r"/r/acme_widget-[0-9a-f]{12}/v1", u) for u in seen)
        assert len(set(seen)) == 2, "one key per run"
    else:
        assert seen == ["http://model/v1"] * 2
    assert (s.loop_agent_dir / "models.json").read_text() == shared, "the shared config must not change"


@pytest.mark.parametrize("summary, level", [
    ({"overall_risk": "high"}, "HIGH"),
    ({"overall_risk": "Low-Medium. The library is tiny."}, "MEDIUM"),
    ({"overall_risk": "Medium (moderate). No critical issues."}, "MEDIUM"),
    ({"overall_risk": "None. The code is non-compiling satire."}, "NONE"),
    ({"overall_risk": None, "by_severity": {"high": 1, "low": 3}}, "HIGH"),
    ({"overall_risk": "unclear", "by_severity": {"critical": 0, "medium": 1}}, "MEDIUM"),
    ({"overall_risk": None, "by_severity": {}}, "NOT_RATED"),
    ({}, "NOT_RATED"),
])
def test_overall_risk_is_always_one_level(summary, level):
    assert overall_risk(summary)[0] == level


def test_permanent_clone_failure_is_skipped(tmp_path, origin, monkeypatch):
    for k in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = _settings(tmp_path, monkeypatch)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/does-not-exist")])
    job = q.claim("w", 100)
    from vapt_pipeline.pipeline import Retryable

    try:
        out = process(job, _sandbox(s, origin), tracing.Tracer(s), s)
        assert out.status == "skipped"
    except Retryable as e:  # local file:// errors read "does not appear to be a git repository"
        assert "git clone failed" in str(e)


def test_e2e_langfuse_trace_tree(tmp_path, origin, monkeypatch):
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")
    s = _settings(tmp_path, monkeypatch)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/widget")])
    job = q.claim("host-w00", 100)

    exporter = InMemorySpanExporter()
    tracer = tracing.Tracer.__new__(tracing.Tracer)
    tracer.settings, tracer.enabled = s, True
    tracer.lf = Langfuse(span_exporter=exporter, environment="vapt", flush_at=1)
    scores = []
    tracer.lf.create_score = lambda **kw: scores.append(kw)

    out = process(job, _sandbox(s, origin), tracer, s)
    tracer.lf.flush()
    assert out.status == "done"

    spans = {sp.name: sp for sp in exporter.get_finished_spans()}
    assert {"vapt.repo", "vapt.clone", "vapt.patch", "vapt.audit"} <= set(spans)
    root = spans["vapt.repo"]
    trace_hex = f"{root.context.trace_id:032x}"
    assert trace_hex == out.result["trace_id"]
    for name in ("vapt.clone", "vapt.patch", "vapt.audit"):
        assert spans[name].parent.span_id == root.context.span_id
    assert root.attributes.get("session.id") == "test-run:acme/widget" or any(
        v == "test-run:acme/widget" for v in root.attributes.values()
    )

    # Loop got a TRACEPARENT pointing at the stage span -> its spans nest under vapt.patch / vapt.audit
    calls = [json.loads(l) for l in (tmp_path / "loop_calls.jsonl").read_text().splitlines()]
    for call, stage in zip(calls, ("vapt.patch", "vapt.audit")):
        _, tid, sid, _ = call["traceparent"].split("-")
        assert tid == trace_hex and sid == f"{spans[stage].context.span_id:016x}"

    by_name = {sc["name"]: sc["value"] for sc in scores}
    assert by_name["patch_status"] == "PATCH_VERIFIED" and by_name["patch_verified"] == 1
    assert by_name["audit_findings"] == 2.0 and by_name["audit_high_critical"] == 1.0
    assert by_name["audit_overall_risk"] == "HIGH" and by_name["pipeline_status"] == "done"
    assert all(sc["trace_id"] == trace_hex for sc in scores)


def test_stage_retried_after_model_error(tmp_path, origin, monkeypatch):
    for k in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    s = _settings(tmp_path, monkeypatch)
    s.stages = ("patch",)
    s.loop_agent_dir.mkdir(parents=True)
    (s.loop_agent_dir / "settings.json").write_text('{"defaultModel": "GLM-5.3", "responseHeaderTimeoutMs": 60000}')
    (s.loop_agent_dir / "auth.json").write_text("{}")
    monkeypatch.setenv("FAKE_LOOP_FAIL_ONCE", str(tmp_path / "failed-once"))
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/widget")])
    job = q.claim("w", 100)
    sb = _sandbox(s, origin)

    out = process(job, sb, tracing.Tracer(s), s)
    p = out.result["stages"]["patch"]
    assert out.status == "done" and p["try"] == 2 and p["verified"] is True and p["model_error"] is False
    res = results_path(s, urls.parse("acme/widget"))
    first = res / "patch.try1"
    assert "timed out waiting for model response" in (first / "stderr.log").read_text()
    assert (first / "transcript.jsonl").is_file() and (res / "patch/transcript.jsonl").is_file()
    # the worker's Loop config raises the timeout and links the user's auth, without touching the user's file
    cfg = json.loads((sb.loop_agent_dir / "settings.json").read_text())
    assert cfg["responseHeaderTimeoutMs"] == s.response_timeout_ms and cfg["defaultModel"] == "GLM-5.3"
    assert (sb.loop_agent_dir / "auth.json").is_symlink()
    assert json.loads((s.loop_agent_dir / "settings.json").read_text())["responseHeaderTimeoutMs"] == 60000
