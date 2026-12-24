"""LLM judge against a fake OpenAI-compatible endpoint (no network, no real model)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from vapt_pipeline import judge, tracing, urls
from vapt_pipeline.config import Settings
from vapt_pipeline.pipeline import process, results_path
from vapt_pipeline.queue import Queue

from test_e2e_fake import _sandbox, _settings, origin  # noqa: F401  (fixture)

GOOD = {
    "verdict": "pass", "overall": 4, "completed": True,
    "scores": {"vulnerability_validity": 5, "reproduction": "4", "fix_correctness": 4.4, "fix_quality": 9,
               "workflow_adherence": 4, "tool_use_efficiency": None, "report_faithfulness": 4},
    "failure_point": None, "strengths": ["real command injection"],
    "issues": [{"severity": "low", "category": "test", "detail": "single input only"}],
    "findings_review": [{"id": "1", "title": "os.system(input())", "judgement": "likely_true", "reason": "direct"}],
    "usable_as_training_data": True, "summary": "Fixed the injection and verified it.",
}


class FakeLLM:
    """Records requests; replies with queued contents (default: GOOD as a ```json fenced block)."""

    def __init__(self):
        self.requests: list[dict] = []
        self.replies: list[tuple[int, str]] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
                code, content = outer.replies.pop(0) if outer.replies else (200, "```json\n" + json.dumps(GOOD) + "\n```")
                if code != 200:
                    self.send_response(code)
                    self.end_headers()
                    self.wfile.write(b"upstream error")
                    return
                usage = {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200}
                if body.get("stream"):  # SSE, split into small deltas like a real server
                    chunks = [{"choices": [{"delta": {"reasoning_content": "checked "}}]},
                              {"choices": [{"delta": {"reasoning_content": "the patch"}}]}]
                    chunks += [{"choices": [{"delta": {"content": content[i:i + 40]}}]} for i in range(0, len(content), 40)]
                    chunks += [{"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": usage}]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for c in chunks:
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                out = {"choices": [{"message": {"content": content, "reasoning_content": "checked the patch"},
                                    "finish_reason": "stop"}], "usage": usage}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture
def llm():
    f = FakeLLM()
    yield f
    f.close()


def _loop_cfg(d: Path, base_url: str) -> None:
    d.mkdir(parents=True, exist_ok=True)
    (d / "settings.json").write_text(json.dumps({"defaultProvider": "soket", "defaultModel": "GLM-5.3"}))
    (d / "models-store.json").write_text(json.dumps({"soket": {"models": [
        {"id": "other", "baseUrl": "http://wrong"}, {"id": "GLM-5.3", "baseUrl": base_url}]}}))
    (d / "auth.json").write_text(json.dumps({"providers": {"soket": {"type": "apiKey", "key": "sk-test"}}}))


def test_resolve_endpoint_from_loop_config(tmp_path, monkeypatch):
    for k in ("VAPT_JUDGE_API_KEY", "SOKET_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    _loop_cfg(tmp_path / "agent", "https://api.example/v1/")
    s = Settings(loop_agent_dir=tmp_path / "agent", model=None, provider=None,
                 judge_model=None, judge_provider=None, judge_base_url=None)
    ep = judge.resolve_endpoint(s)
    assert (ep.model, ep.provider, ep.base_url, ep.api_key) == ("GLM-5.3", "soket", "https://api.example/v1", "sk-test")
    s.judge_model = "other"
    assert judge.resolve_endpoint(s).base_url == "http://wrong"
    # separate judge endpoint: needs its own model, and never gets the agent's provider key
    s.judge_base_url, s.judge_model = "http://judge-host/v1/", None
    with pytest.raises(judge.JudgeError, match="VAPT_JUDGE_MODEL"):
        judge.resolve_endpoint(s)
    s.judge_model = "qwen-judge"
    ep = judge.resolve_endpoint(s)
    assert (ep.model, ep.base_url, ep.api_key) == ("qwen-judge", "http://judge-host/v1", "")
    monkeypatch.setenv("VAPT_JUDGE_API_KEY", "sk-judge")
    assert judge.resolve_endpoint(s).api_key == "sk-judge"
    with pytest.raises(judge.JudgeError):
        judge.resolve_endpoint(Settings(loop_agent_dir=tmp_path / "none", judge_base_url=None, judge_provider=None, provider="nobody"))


def test_parse_and_normalize():
    assert judge.parse_json('<think>hmm {"a":1}</think>\nsure: {"verdict": "PASS"} done') == {"verdict": "PASS"}
    assert judge.parse_json("no json here") is None
    n = judge.normalize(GOOD, judge.DIMENSIONS["patch"])
    assert n["scores"] == {"vulnerability_validity": 5, "reproduction": 4, "fix_correctness": 4, "fix_quality": 5,
                           "workflow_adherence": 4, "tool_use_efficiency": None, "report_faithfulness": 4}
    assert judge.normalize({"verdict": "great", "overall": "x"}, {})["verdict"] is None


def test_evidence_is_bounded_and_keeps_the_end(tmp_path):
    sd = tmp_path / "patch"
    (sd / "run" / "attempt-1").mkdir(parents=True)
    (sd / "run" / "report.md").write_text("# report\n" + "x" * 50_000)
    (sd / "run" / "attempt-1" / "candidate.patch").write_text("--- a/app.py\n+++ b/app.py\n")
    events = [{"type": "user", "turn": 0, "text": "Run the defensive workflow"}]
    events += [{"type": "tool_call", "turn": i, "tool": "mcp__defensive__read", "arguments": {"path": f"f{i}"}} for i in range(1, 3000)]
    events += [{"type": "response", "turn": 3000, "text": "", "error": "HTTP 504 Gateway Timeout"}]
    (sd / "transcript.jsonl").write_text("\n".join(map(json.dumps, events)))
    ev = judge.build_evidence(sd, "patch", {"stage": "patch", "error": "HTTP 504"}, max_chars=30_000)
    assert len(ev) < 34_000
    assert "Run the defensive workflow" in ev and "candidate.patch" in ev and "--- a/app.py" in ev
    assert "MODEL ERROR: HTTP 504" in ev, "the transcript tail (where it broke) must survive clipping"
    assert "2999 tool calls" in ev


def test_judge_stage_retries_repairs_and_writes(tmp_path, llm, monkeypatch):
    sd = tmp_path / "audit"
    sd.mkdir()
    llm.replies = [(503, ""), (200, "I think it is fine."), (200, json.dumps(GOOD | {"verdict": "partial"}))]
    ep = judge.Endpoint("GLM-5.3", "soket", llm.url, "sk-test")
    j = judge.judge_stage(judge.Client(ep, timeout=10, retries=2), sd, "audit", None)
    assert j["verdict"] == "partial" and j["reasoning"] == "checked the patch"
    assert set(j["scores"]) == set(judge.DIMENSIONS["audit"])
    assert j["judge"]["usage"]["prompt_tokens"] == 2000  # both rounds counted
    assert json.loads((sd / "judge.json").read_text())["verdict"] == "partial"
    assert llm.requests[0]["path"] == "/v1/chat/completions" and llm.requests[0]["auth"] == "Bearer sk-test"
    assert llm.requests[-1]["body"]["model"] == "GLM-5.3" and llm.requests[-1]["body"]["temperature"] == 0

    assert llm.requests[-1]["body"]["stream"] is True

    monkeypatch.setenv("VAPT_JUDGE_STREAM", "0")  # plain JSON completions work too
    j = judge.judge_stage(judge.Client(ep, timeout=10, retries=0), sd, "audit", None)
    assert j["verdict"] == "pass" and j["reasoning"] == "checked the patch" and llm.requests[-1]["body"]["stream"] is False

    llm.replies = [(504, "")]  # gateway timeout at full budget -> one retry with half the evidence
    j = judge.judge_stage(judge.Client(ep, timeout=10, retries=0), sd, "audit", None)
    assert j["verdict"] == "pass" and j["judge"]["shrunk_after"]

    llm.replies = [(400, "")]
    bad = judge.judge_stage(judge.Client(ep, timeout=10, retries=0), sd, "audit", None)
    assert bad["verdict"] is None and "HTTP 400" in bad["error"]


def test_pipeline_runs_judge_and_scores(tmp_path, origin, monkeypatch, llm):  # noqa: F811
    from langfuse import Langfuse
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("LANGFUSE_HOST", "http://127.0.0.1:9")
    # own key: Langfuse caches one client per public key, and other tests installed their own exporter
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-judge-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-judge-test")
    monkeypatch.delenv("VAPT_JUDGE_API_KEY", raising=False)
    s = _settings(tmp_path, monkeypatch)
    s.judge, s.judge_base_url, s.judge_model = True, None, None
    _loop_cfg(s.loop_agent_dir, llm.url)
    q = Queue(s.queue_url)
    q.add_many([urls.parse("acme/widget")])
    job = q.claim("w", 100)

    exporter = InMemorySpanExporter()
    tracer = tracing.Tracer.__new__(tracing.Tracer)
    tracer.settings, tracer.enabled = s, True
    tracer.lf = Langfuse(public_key="pk-lf-judge-test", span_exporter=exporter, environment="vapt", flush_at=1)
    scores = []
    tracer.lf.create_score = lambda **kw: scores.append(kw)

    out = process(job, _sandbox(s, origin), tracer, s)
    tracer.lf.flush()
    assert out.status == "done"
    assert out.result["stages"]["patch"]["judge"]["verdict"] == "pass"
    assert out.result["stages"]["audit"]["judge"]["model"] == "GLM-5.3"
    res = results_path(s, urls.parse("acme/widget"))
    assert json.loads((res / "patch/judge.json").read_text())["overall"] == 4
    assert json.loads((res / "job.json").read_text())["stages"]["audit"]["judge"]["verdict"] == "pass"

    # the judge saw the agent's patch and its workflow
    prompt = llm.requests[0]["body"]["messages"][1]["content"]
    assert "candidate.patch" in prompt and "CALL mcp__defensive__prepare_task" in prompt

    spans = {sp.name: sp for sp in exporter.get_finished_spans()}
    root = spans["vapt.repo"]
    for st in ("patch", "audit"):
        assert spans[f"vapt.judge.{st}"].parent.span_id == root.context.span_id
    by = {sc["name"]: sc["value"] for sc in scores}
    assert by["judge_patch_verdict"] == "PASS" and by["judge_patch_overall"] == 4.0
    assert by["judge_audit_usable"] == 1 and by["judge_patch_fix_correctness"] == 4.0


def test_judge_cli_on_saved_results(tmp_path, monkeypatch, llm, capsys):
    from vapt_pipeline import cli

    d = tmp_path / "data" / "results" / "ab" / "acme__widget"
    for st in ("patch", "patch.try1", "audit"):
        (d / st).mkdir(parents=True)
    (d / "job.json").write_text(json.dumps({"repo": "acme/widget", "stages": {"patch": {"stage": "patch"}, "audit": {}}}))
    _loop_cfg(tmp_path / "agent", llm.url)
    for k, v in {"VAPT_DATA_DIR": str(tmp_path / "data"), "LOOP_CODING_AGENT_DIR": str(tmp_path / "agent")}.items():
        monkeypatch.setenv(k, v)
    for k in ("LANGFUSE_HOST", "LANGFUSE_BASE_URL", "VAPT_MODEL", "VAPT_PROVIDER", "VAPT_JUDGE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.chdir(tmp_path)

    assert cli.main(["judge", "--include-tries"]) == 0
    assert len(llm.requests) == 3
    assert (d / "patch.try1" / "judge.json").is_file()
    assert json.loads((d / "job.json").read_text())["stages"]["patch"]["judge"]["verdict"] == "pass"
    assert cli.main(["judge", "--stage", "audit"]) == 0 and len(llm.requests) == 3  # cached
    assert "(cached)" in capsys.readouterr().out
