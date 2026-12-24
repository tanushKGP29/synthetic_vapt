"""LLM judge: grade what a `/patch` or `/audit` stage produced, and how the agent got there.

It reads a stage's results dir (report, patches, grades, findings, and the transcript of reasoning and
tool calls), sends one condensed evidence bundle to the same OpenAI-compatible endpoint Loop uses
(model/provider/baseUrl/key resolved from Loop's config unless VAPT_JUDGE_* overrides them), and writes
`<stage>/judge.json`:

    {verdict: pass|partial|fail, overall: 1-5, completed, scores: {dimension: 1-5|null},
     failure_point, strengths, issues[], findings_review[] (audit), usable_as_training_data, summary,
     judge: {model, provider, base_url, usage, secs, evidence_chars}, reasoning}

The pipeline runs it after the stages (VAPT_JUDGE=1); `vapt judge` re-grades saved results.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Settings

VERDICTS = ("pass", "partial", "fail")

DIMENSIONS = {
    "patch": {
        "vulnerability_validity": "Is the vulnerability the agent chose real, reachable by an attacker, and the most severe one it could justify?",
        "reproduction": "Does the agent's test actually trigger the vulnerability (fails before the fix, passes after), not a mock or tautology?",
        "fix_correctness": "Does the patch remove the root cause for all inputs, not just the test case, without breaking behaviour?",
        "fix_quality": "Is the patch minimal, idiomatic and free of unrelated changes, weakened checks or disabled tests?",
        "workflow_adherence": "Did the agent follow the required steps (prepare_task, investigate, reproduce, fix, grade_patch, report) in order, using only the sandbox tools?",
        "tool_use_efficiency": "Were tool calls purposeful, without loops, repeated failing commands or aimless reading?",
        "report_faithfulness": "Do the agent's final claims match the evidence (grade results, tool output), with no invented results?",
    },
    "audit": {
        "finding_validity": "Are the submitted findings real vulnerabilities in this code (true positives), not style issues or scanner noise?",
        "evidence_quality": "Does each finding cite the exact file/lines and explain source -> sink reachability with evidence the agent actually read?",
        "severity_calibration": "Are severity and confidence proportionate to real exploitability and impact?",
        "coverage": "Did the agent examine the security-relevant surface (entry points, input handling, auth, secrets, deserialization, subprocess, files) for this repo?",
        "workflow_adherence": "Did the agent follow the required steps (prepare_audit, run_analyzer, triage baseline hits, investigate, submit_finding, finish) using only the sandbox tools?",
        "tool_use_efficiency": "Were tool calls purposeful, without loops, repeated failing commands or aimless reading?",
        "report_faithfulness": "Do the agent's final claims match the evidence, with no invented code, files or results?",
    },
}

SYSTEM = """You are a senior application-security engineer grading the work of an autonomous security agent.
The agent ran inside a sandbox on one GitHub repository. You get its task instructions, the files it produced,
the pipeline's run summary, and a condensed transcript of its reasoning and tool calls.

Grade strictly from the evidence given. Do not assume work happened if the transcript or files do not show it.
Do not reward confident wording. A stage that ended early (timeout, model/transport error) can still be graded on
what it did; say where and why it stopped. If a dimension cannot be judged from the evidence, give null for it.

Scale for every dimension and for "overall": 1 = wrong or absent, 2 = poor, 3 = acceptable with clear flaws,
4 = good, 5 = excellent and verified by the evidence.
verdict: "pass" = the workflow completed and its output is sound; "partial" = useful work but incomplete or
flawed; "fail" = no valid output, or the output is wrong or misleading.

Reply with ONE JSON object and nothing else, with exactly these keys:
{
  "verdict": "pass" | "partial" | "fail",
  "overall": 1-5,
  "completed": true | false,
  "scores": {<dimension>: 1-5 or null, ...},
  "failure_point": string or null,
  "strengths": [string, ...],
  "issues": [{"severity": "high" | "medium" | "low", "category": string, "detail": string}, ...],
  "findings_review": [{"id": string, "title": string, "judgement": "likely_true" | "plausible" | "likely_false" | "unverifiable", "reason": string}, ...],
  "usable_as_training_data": true | false,
  "summary": string
}
"findings_review" covers each vulnerability the agent claimed (audit findings, or the patch stage's chosen bug); use [] if none."""


class JudgeError(RuntimeError):
    pass


# --------------------------------------------------------------------------- endpoint


@dataclass
class Endpoint:
    model: str
    provider: str
    base_url: str
    api_key: str


def resolve_endpoint(settings: Settings) -> Endpoint:
    """Two modes:
    - separate endpoint: VAPT_JUDGE_BASE_URL is set -> VAPT_JUDGE_MODEL is required and only VAPT_JUDGE_API_KEY
      is sent (never the agent's provider key, which belongs to another server; empty = no auth header).
    - same endpoint as the agent (default): VAPT_JUDGE_MODEL/PROVIDER, else VAPT_MODEL/PROVIDER, else Loop's
      config; baseUrl from Loop's models-store.json, key from Loop's auth.json.
    """
    if settings.judge_base_url:
        if not settings.judge_model:
            raise JudgeError("VAPT_JUDGE_BASE_URL is set, so VAPT_JUDGE_MODEL must name a model on that endpoint")
        return Endpoint(model=settings.judge_model, provider=settings.judge_provider or "judge",
                        base_url=settings.judge_base_url.rstrip("/"), api_key=os.environ.get("VAPT_JUDGE_API_KEY") or "")
    agent_dir = settings.loop_agent_dir
    cfg = _json(agent_dir / "settings.json")
    model = settings.judge_model or settings.model or cfg.get("defaultModel") or "GLM-5.3"
    provider = settings.judge_provider or settings.provider or cfg.get("defaultProvider") or "soket"

    base_url = None
    for f in ("models-store.json", "models.json"):
        base_url = _find_base_url(_json(agent_dir / f), provider, model)
        if base_url:
            break
    if not base_url:
        base_url = ((cfg.get("providers") or {}).get(provider) or {}).get("baseUrl")
    if not base_url:
        raise JudgeError(f"no baseUrl for provider {provider!r} model {model!r} in {agent_dir}; set VAPT_JUDGE_BASE_URL")

    key = os.environ.get("VAPT_JUDGE_API_KEY") or os.environ.get(f"{provider.upper().replace('-', '_')}_API_KEY")
    if not key:
        entry = (_json(agent_dir / "auth.json").get("providers") or {}).get(provider) or {}
        key = entry.get("key") or entry.get("apiKey") or entry.get("access")
    if not key:
        raise JudgeError(f"no API key for provider {provider!r} in {agent_dir}/auth.json; set VAPT_JUDGE_API_KEY")
    return Endpoint(model=model, provider=provider, base_url=base_url.rstrip("/"), api_key=key)


def _find_base_url(store: dict, provider: str, model: str) -> str | None:
    providers = store.get("providers") or {}
    if isinstance(providers, list):  # Loop's settings.json/models.json: [{"id": ..., "baseUrl": ...}]
        providers = {p.get("id"): p for p in providers if isinstance(p, dict)}
    p = store.get(provider) or providers.get(provider) or {}
    if not isinstance(p, dict):
        p = {}
    models = p.get("models") or []
    for m in models:
        if isinstance(m, dict) and (m.get("id") == model or m.get("name") == model) and m.get("baseUrl"):
            return m["baseUrl"]
    if p.get("baseUrl"):
        return p["baseUrl"]
    for m in models:  # same provider, other model: same server
        if isinstance(m, dict) and m.get("baseUrl"):
            return m["baseUrl"]
    return None


class Client:
    """Minimal OpenAI-compatible chat client (stdlib only), with retries on transient errors."""

    def __init__(self, ep: Endpoint, timeout: int = 600, max_tokens: int = 12000, retries: int = 3):
        self.ep, self.timeout, self.max_tokens, self.retries = ep, timeout, max_tokens, retries

    def chat(self, messages: list[dict]) -> dict:
        """Streams by default: a gateway that cuts idle requests (nginx's 60s read timeout on the soket
        endpoint) keeps the connection open while reasoning tokens flow. VAPT_JUDGE_STREAM=0 disables it."""
        stream = os.environ.get("VAPT_JUDGE_STREAM", "1") != "0"
        body = {"model": self.ep.model, "messages": messages, "temperature": 0, "max_tokens": self.max_tokens,
                "stream": stream}
        if stream:
            body["stream_options"] = {"include_usage": True}
        last: Exception | None = None
        for i in range(self.retries + 1):
            if i:
                time.sleep(min(60, 5 * 2 ** (i - 1)))
            req = urllib.request.Request(
                f"{self.ep.base_url}/chat/completions", data=json.dumps(body).encode(), method="POST",
                headers={"Content-Type": "application/json",
                         "Accept": "text/event-stream" if stream else "application/json",
                         **({"Authorization": f"Bearer {self.ep.api_key}"} if self.ep.api_key else {})},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    if "text/event-stream" in (r.headers.get("Content-Type") or ""):
                        out = _read_sse(r)
                    else:
                        out = _from_completion(json.loads(r.read()))
            except urllib.error.HTTPError as e:
                detail = " ".join(e.read()[:500].decode(errors="replace").split())
                last = JudgeError(f"HTTP {e.code}: {detail}")
                if e.code in (408, 409, 429) or e.code >= 500:
                    continue
                raise last from e
            except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError, JudgeError) as e:
                last = e if isinstance(e, JudgeError) else JudgeError(f"{type(e).__name__}: {e}")
                continue
            if not out["content"] and not out["reasoning"]:
                last = JudgeError(f"empty response (finish_reason={out['finish_reason']})")
                continue
            return out
        raise last or JudgeError("no response")


def _from_completion(data: dict) -> dict:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return {"content": content, "reasoning": msg.get("reasoning_content") or msg.get("reasoning") or "",
            "finish_reason": choice.get("finish_reason"), "usage": data.get("usage") or {}}


def _read_sse(r) -> dict:
    """Accumulate an OpenAI chat-completions SSE stream (content, reasoning_content, usage)."""
    content: list[str] = []
    reasoning: list[str] = []
    finish = None
    usage: dict = {}
    for raw in r:
        line = raw.decode("utf-8", errors="replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except json.JSONDecodeError:
            continue
        if chunk.get("error"):
            raise JudgeError(f"stream error: {str(chunk['error'])[:300]}")
        if chunk.get("usage"):
            usage = chunk["usage"]
        for ch in chunk.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            if d.get("reasoning_content") or d.get("reasoning"):
                reasoning.append(d.get("reasoning_content") or d.get("reasoning"))
            finish = ch.get("finish_reason") or finish
    return {"content": "".join(content), "reasoning": "".join(reasoning), "finish_reason": finish, "usage": usage}


# --------------------------------------------------------------------------- evidence

STAGE_JSON_RE = re.compile(r"^\d+_[a-z_]+\.json$")


def build_evidence(stage_dir: Path, stage: str, summary: dict | None, max_chars: int = 120_000) -> str:
    """One markdown document with everything the judge needs, each part capped so the whole fits the budget."""
    run = stage_dir / "run"
    events = _transcript(stage_dir / "transcript.jsonl")
    task = next((e.get("text") or "" for e in events if e.get("type") == "user"), "")

    parts: list[tuple[str, str, int]] = []  # (title, body, cap)
    parts.append(("Task instructions given to the agent", task, 8_000))
    if summary:
        s = {k: v for k, v in summary.items() if k not in ("artifacts",)}
        parts.append(("Pipeline run summary", json.dumps(s, indent=1, default=str), 4_000))
    parts.append(("Stage report (report.md)", _read(run / "report.md"), 10_000))
    parts.append(("report.json", _read(run / "report.json"), 5_000))
    stage_files = sorted(p for p in run.glob("*.json") if STAGE_JSON_RE.match(p.name))
    if stage_files:
        parts.append(("Workflow stage records", "\n".join(f"{p.name}: {_read(p).strip()}" for p in stage_files), 5_000))

    if stage == "patch":
        for att in sorted(run.glob("attempt-*")):
            parts.append((f"{att.name}/candidate.patch (the fix)", _read(att / "candidate.patch"), 14_000))
            parts.append((f"{att.name}/agent_tests.patch (the reproduction test)", _read(att / "agent_tests.patch"), 8_000))
            parts.append((f"{att.name}/grade.json (independent grading of the fix)", _read(att / "grade.json"), 5_000))
    else:
        findings = _read(run / "findings.json") or _read(run / "out" / "findings.jsonl")
        parts.append(("Submitted findings", findings, 18_000))
        parts.append(("Static-analyzer baseline hits (first part)", _read(run / "baseline_findings.json"), 4_000))

    parts.append(("Agent workflow transcript (condensed)", condense_transcript(events), 45_000))
    parts.append(("stderr (tail)", _tail(_read(stage_dir / "stderr.log"), 2_000), 2_000))

    # Shrink every cap proportionally if the total would exceed max_chars.
    total = sum(min(len(b), c) for _, b, c in parts if b.strip())
    scale = min(1.0, max_chars / total) if total else 1.0
    out = [f"# Stage under review: /{stage}\n"]
    for title, body, cap in parts:
        body = body.strip()
        out.append(f"## {title}\n" + (_clip(body, int(cap * scale)) if body else "(missing)") + "\n")
    return "\n".join(out)


def condense_transcript(events: list[dict]) -> str:
    """One line per event: reasoning, replies, tool calls (args) and results, so the whole workflow is visible."""
    if not events:
        return "(no transcript: the agent's session was not captured)"
    lines: list[str] = []
    tools: dict[str, int] = {}
    errors = 0
    for e in events:
        t, turn = e.get("type"), e.get("turn")
        if t == "user":
            continue
        if t == "reasoning":
            lines.append(f"[t{turn}] THINK: {_one(e.get('text'), 500)}")
        elif t == "response":
            lines.append(f"[t{turn}] SAY: {_one(e.get('text'), 700)}")
        elif t == "tool_call":
            name = e.get("tool") or "?"
            tools[name] = tools.get(name, 0) + 1
            lines.append(f"[t{turn}] CALL {name} {_one(json.dumps(e.get('arguments'), default=str), 400)}")
        elif t == "tool_result":
            bad = bool(e.get("is_error"))
            errors += bad
            lines.append(f"[t{turn}]   -> {'ERROR' if bad else 'ok'}: {_one(e.get('text'), 350)}")
        if e.get("error"):
            lines.append(f"[t{turn}] MODEL ERROR: {_one(e.get('error'), 300)}")
    turns = max((e.get("turn") or 0) for e in events)
    head = (f"{turns} turns, {sum(tools.values())} tool calls ({errors} errors). Tools: "
            + ", ".join(f"{k}x{v}" for k, v in sorted(tools.items(), key=lambda kv: -kv[1])))
    return head + "\n" + "\n".join(lines)


# --------------------------------------------------------------------------- judging


def judge_stage(client: Client, stage_dir: Path, stage: str, summary: dict | None, max_chars: int = 120_000) -> dict:
    """Grade one stage dir; writes and returns judge.json. Never raises: errors land in the result."""
    t0 = time.time()
    j = _judge_once(client, stage_dir, stage, summary, max_chars)
    if j.get("error") and re.search(r"HTTP 5\d\d|timed? ?out", j["error"], re.I) and max_chars > 20_000:
        # Gateways that time out before the first token: a smaller prompt starts streaming sooner.
        j = _judge_once(client, stage_dir, stage, summary, max_chars // 2)
        j["judge"]["shrunk_after"] = "gateway error at full evidence budget"
    j["judge"]["secs"] = round(time.time() - t0, 1)
    (stage_dir / "judge.json").write_text(json.dumps(j, indent=2, default=str))
    return j


def _judge_once(client: Client, stage_dir: Path, stage: str, summary: dict | None, max_chars: int) -> dict:
    t0 = time.time()
    meta = {"model": client.ep.model, "provider": client.ep.provider, "base_url": client.ep.base_url}
    evidence = build_evidence(stage_dir, stage, summary, max_chars)
    dims = DIMENSIONS[stage]
    user = (
        evidence
        + "\n\n# Grading dimensions for this stage\n"
        + "\n".join(f"- {k}: {v}" for k, v in dims.items())
        + "\n\nReturn the JSON object now. Use exactly these keys in \"scores\": " + ", ".join(dims) + "."
    )
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    result: dict[str, Any]
    try:
        resp = client.chat(messages)
        parsed = parse_json(resp["content"])
        if parsed is None:  # one repair round
            messages += [{"role": "assistant", "content": resp["content"][-4000:]},
                         {"role": "user", "content": "That was not a single valid JSON object. Reply with only the JSON object."}]
            resp2 = client.chat(messages)
            resp = {**resp2, "usage": _add_usage(resp["usage"], resp2["usage"])}
            parsed = parse_json(resp["content"])
        if parsed is None:
            raise JudgeError(f"unparseable judge output: {resp['content'][:300]!r}")
        result = normalize(parsed, dims)
        result["reasoning"] = resp.get("reasoning") or ""
        meta["usage"] = resp.get("usage")
        meta["finish_reason"] = resp.get("finish_reason")
    except Exception as e:  # noqa: BLE001 -- the judge must never fail the job
        result = {"verdict": None, "overall": None, "error": f"{type(e).__name__}: {e}"[:1000]}
    meta["secs"] = round(time.time() - t0, 1)
    meta["evidence_chars"] = len(user)
    meta["created_at"] = time.time()
    result["judge"] = meta
    result["stage"] = stage
    return result


def normalize(d: dict, dims: dict) -> dict:
    """Coerce the model's JSON into the schema so downstream scores are typed."""
    def score(v: Any) -> int | None:
        try:
            return max(1, min(5, int(round(float(v)))))
        except (TypeError, ValueError):
            return None

    verdict = str(d.get("verdict") or "").strip().lower()
    raw_scores = d.get("scores") if isinstance(d.get("scores"), dict) else {}
    return {
        "verdict": verdict if verdict in VERDICTS else None,
        "overall": score(d.get("overall")),
        "completed": bool(d.get("completed")),
        "scores": {k: score(raw_scores.get(k)) for k in dims},
        "failure_point": d.get("failure_point") or None,
        "strengths": [str(x) for x in d.get("strengths") or []][:20],
        "issues": [i for i in d.get("issues") or [] if isinstance(i, dict)][:40],
        "findings_review": [f for f in d.get("findings_review") or [] if isinstance(f, dict)][:60],
        "usable_as_training_data": bool(d.get("usable_as_training_data")),
        "summary": str(d.get("summary") or ""),
    }


def short(j: dict) -> dict:
    """What goes into job.json / the queue row: the headline numbers, not the whole review."""
    return {k: j.get(k) for k in ("verdict", "overall", "completed", "scores", "usable_as_training_data", "summary", "error")} | {
        "model": (j.get("judge") or {}).get("model")}


def parse_json(text: str) -> dict | None:
    if not text:
        return None
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start:end + 1])
    for c in candidates:
        try:
            v = json.loads(c)
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            continue
    return None


# --------------------------------------------------------------------------- Langfuse


def record(tracer, trace_id: str | None, stage: str, j: dict) -> None:
    """Judge span (evaluator) + scores on the repo trace. Call inside the trace's context, or pass trace_id."""
    if not tracer.lf or not trace_id:
        return
    meta = j.get("judge") or {}
    usage = meta.get("usage") or {}
    kw: dict[str, Any] = {}
    if not _in_trace(trace_id):
        kw["trace_context"] = {"trace_id": trace_id}
    with tracer.lf.start_as_current_observation(
        name=f"vapt.judge.{stage}", as_type="generation", model=meta.get("model"),
        input={"stage": stage, "evidence_chars": meta.get("evidence_chars")},
        output={k: v for k, v in j.items() if k not in ("judge", "reasoning")},
        metadata={"provider": meta.get("provider"), "secs": meta.get("secs"), "reasoning": (j.get("reasoning") or "")[:20000]},
        usage_details={k: int(v) for k, v in {"input": usage.get("prompt_tokens"), "output": usage.get("completion_tokens")}.items() if v},
        level="ERROR" if j.get("error") else None, status_message=(j.get("error") or None),
        **kw,
    ):
        pass
    if j.get("error"):
        tracer.score(trace_id, f"judge_{stage}_verdict", "ERROR", "CATEGORICAL", comment=j["error"][:500])
        return
    tracer.score(trace_id, f"judge_{stage}_verdict", (j.get("verdict") or "unknown").upper(), "CATEGORICAL",
                 comment=(j.get("summary") or "")[:1000] or None)
    if j.get("overall") is not None:
        tracer.score(trace_id, f"judge_{stage}_overall", float(j["overall"]), "NUMERIC")
    for k, v in (j.get("scores") or {}).items():
        if v is not None:
            tracer.score(trace_id, f"judge_{stage}_{k}", float(v), "NUMERIC")
    tracer.score(trace_id, f"judge_{stage}_usable", 1 if j.get("usable_as_training_data") else 0, "BOOLEAN")


def _in_trace(trace_id: str) -> bool:
    try:
        from opentelemetry import trace
    except ImportError:
        return False
    ctx = trace.get_current_span().get_span_context()
    return ctx.is_valid and f"{ctx.trace_id:032x}" == trace_id


# --------------------------------------------------------------------------- helpers


def _transcript(p: Path) -> list[dict]:
    out = []
    try:
        for line in p.read_text(errors="replace").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    except OSError:
        pass
    return out


def _json(p: Path) -> dict:
    try:
        v = json.loads(p.read_text())
        return v if isinstance(v, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _read(p: Path) -> str:
    try:
        return p.read_text(errors="replace")
    except OSError:
        return ""


def _one(s: Any, n: int) -> str:
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[:n] + "…"


def _tail(s: str, n: int) -> str:
    return s if len(s) <= n else "…" + s[-n:]


def _clip(s: str, n: int) -> str:
    """Keep head and tail (the end of a transcript or report is where it succeeded or broke)."""
    if len(s) <= n:
        return s
    n = max(n, 400)
    h = int(n * 0.6)
    return s[:h] + f"\n…[{len(s) - n} chars omitted]…\n" + s[-(n - h):]


def _add_usage(a: dict, b: dict) -> dict:
    return {k: (a.get(k) or 0) + (b.get(k) or 0) for k in set(a) | set(b) if isinstance(a.get(k, 0), int) and isinstance(b.get(k, 0), int)}
