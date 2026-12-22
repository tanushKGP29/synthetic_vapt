"""Read Loop's sqlite session store after a headless run (adapted from cyber-live-range).

loop-defensive's headless mode points Loop at
`$HOME/.cache/defensive/loop/<workflow>-<ts>/sessions/sessions.db`. Each worker has
its own HOME and the dir is wiped per job; the caller excludes the databases that
were there before the stage, so every session left belongs to the stage that just
ran. We export the raw entries (lossless: thinking, tool calls, tool results, usage)
plus a summary used for Langfuse metadata.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
from collections.abc import Collection
from pathlib import Path


def find_dbs(cache_loop_dir: Path, since: float) -> list[Path]:
    if not cache_loop_dir.is_dir():
        return []
    dbs = [p for p in cache_loop_dir.glob("*/sessions/sessions.db") if p.stat().st_mtime >= since - 1]
    return sorted(dbs, key=lambda p: p.stat().st_mtime)


def _rows(db: Path) -> list[tuple[str, int, str]]:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=10)
    try:
        return con.execute(
            "SELECT e.session_id, e.entry_seq, e.payload FROM session_entries e "
            "JOIN sessions s ON s.id = e.session_id ORDER BY s.created_at, e.entry_seq"
        ).fetchall()
    finally:
        con.close()


def summarize(payloads: list[dict]) -> dict:
    turns = tool_calls = tool_errors = 0
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0}
    thinking_chars = 0
    tools: dict[str, int] = {}
    models: set[str] = set()
    for p in payloads:
        if p.get("type") != "message":
            continue
        msg = p.get("message") or {}
        role = msg.get("role")
        if role == "assistant":
            turns += 1
            if msg.get("model"):
                models.add(str(msg["model"]))
            for b in msg.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "thinking":
                    thinking_chars += len(b.get("thinking") or "")
                elif b.get("type") in ("toolCall", "tool_use"):
                    tool_calls += 1
                    name = str(b.get("name"))
                    tools[name] = tools.get(name, 0) + 1
            u = msg.get("usage") or {}
            tokens["input"] += u.get("input") or 0
            tokens["output"] += u.get("output") or 0
            tokens["reasoning"] += u.get("reasoning") or 0
            tokens["cache_read"] += u.get("cacheRead") or u.get("cache_read") or 0
        elif role == "toolResult" and msg.get("isError"):
            tool_errors += 1
    return {
        "turns": turns, "tool_calls": tool_calls, "tool_errors": tool_errors,
        "tokens": tokens, "thinking_chars": thinking_chars, "tools": tools, "models": sorted(models),
    }


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content or [] if isinstance(b, dict) and b.get("type") == "text")


def transcript_events(entries: list[tuple[str, int, dict]], stage: str | None = None) -> list[dict]:
    """One event per reasoning block, response, tool call and tool result, in order, untruncated.

    Event types: user | reasoning | response | tool_call | tool_result.
    Assistant events carry `turn`, `model` and (on the first event of the turn) `usage` and `stop_reason`.
    """
    events: list[dict] = []
    turn = 0
    for sid, seq, p in entries:
        if p.get("type") != "message":
            continue
        m = p.get("message") or {}
        role = m.get("role")
        base = {"stage": stage, "session_id": sid, "seq": seq, "ts": m.get("timestamp") or p.get("timestamp")}
        if role == "user":
            events.append({**base, "type": "user", "text": _text(m.get("content"))})
        elif role == "assistant":
            turn += 1
            head = {"turn": turn, "model": m.get("model"), "usage": m.get("usage"), "stop_reason": m.get("stopReason")}
            blocks = [b for b in m.get("content") or [] if isinstance(b, dict)]
            if not blocks:  # e.g. a turn that ended in a provider error
                events.append({**base, **head, "type": "response", "text": "", "error": m.get("errorMessage")})
            for b in blocks:
                t = b.get("type")
                if t == "thinking":
                    ev = {"type": "reasoning", "text": b.get("thinking", "")}
                elif t == "text":
                    ev = {"type": "response", "text": b.get("text", "")}
                elif t in ("toolCall", "tool_use"):
                    ev = {"type": "tool_call", "tool": b.get("name"), "call_id": b.get("id"),
                          "arguments": b.get("arguments", b.get("input"))}
                else:
                    continue
                events.append({**base, **head, **ev})
                head = {"turn": turn, "model": m.get("model")}  # usage only once per turn
        elif role == "toolResult":
            events.append({
                **base, "type": "tool_result", "tool": m.get("toolName"), "call_id": m.get("toolCallId"),
                "is_error": bool(m.get("isError") or (m.get("details") or {}).get("is_error")),
                "text": _text(m.get("content")),
            })
    return events


def write_transcript(entries: list[tuple[str, int, dict]], path: Path, stage: str | None = None) -> int:
    events = transcript_events(entries, stage)
    with open(path, "w", encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return len(events)


def transcript_from_session_gz(session_gz: Path, path: Path, stage: str | None = None) -> int:
    """Rebuild transcript.jsonl from a saved session.jsonl.gz."""
    with gzip.open(session_gz, "rt", encoding="utf-8") as fh:
        rows = [json.loads(l) for l in fh if l.strip()]
    return write_transcript([(r["session_id"], r["seq"], r["entry"]) for r in rows], path, stage)


def export(
    cache_loop_dir: Path, since: float, out: Path | None, transcript: Path | None = None,
    stage: str | None = None, exclude: Collection[Path] = (),
) -> dict:
    """Write all sessions' raw entries to `out` (jsonl.gz), an event `transcript` (.jsonl), and return a summary.

    `exclude`: databases of earlier stages, which `since` alone can't tell apart when
    one stage ends within a second of the next one's start.
    """
    entries: list[tuple[str, int, dict]] = []
    payloads: list[dict] = []
    session_ids: list[str] = []
    fh = gzip.open(out, "wt", encoding="utf-8") if out else None
    try:
        for db in find_dbs(cache_loop_dir, since):
            if db in exclude:
                continue
            try:
                rows = _rows(db)
            except sqlite3.Error as e:
                payloads.append({"type": "capture_error", "db": str(db), "error": str(e)})
                continue
            for sid, seq, raw in rows:
                if sid not in session_ids:
                    session_ids.append(sid)
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                payloads.append(payload)
                entries.append((sid, seq, payload))
                if fh:
                    fh.write(json.dumps({"session_id": sid, "seq": seq, "entry": payload}, ensure_ascii=False) + "\n")
    finally:
        if fh:
            fh.close()
    if transcript and entries:
        write_transcript(entries, transcript, stage)
    summary = summarize(payloads)
    summary["session_ids"] = session_ids
    return summary
