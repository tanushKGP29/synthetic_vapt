import json
import sqlite3
import time
from pathlib import Path

import pytest

from vapt_pipeline import session_capture, urls
from vapt_pipeline.queue import Queue
import subprocess

from vapt_pipeline.sandbox import _tree_bytes, image_component, task_slug


@pytest.mark.parametrize("raw,key,ref", [
    ("https://github.com/Owner/Repo", "owner/repo", None),
    ("https://github.com/owner/repo.git", "owner/repo", None),
    ("http://www.github.com/owner/repo/", "owner/repo", None),
    ("github.com/owner/re.po", "owner/re.po", None),
    ("git@github.com:owner/repo.git", "owner/repo", None),
    ("owner/repo", "owner/repo", None),
    ("https://github.com/owner/repo/tree/feat/x", "owner/repo", "feat/x"),
    ("https://github.com/owner/repo/blob/main/a.py", "owner/repo", None),
    ("https://github.com/owner/repo?tab=readme", "owner/repo", None),
])
def test_parse(raw, key, ref):
    r = urls.parse(raw)
    assert r is not None and r.key == key and r.ref == ref
    assert r.url.startswith("https://github.com/")


@pytest.mark.parametrize("raw", ["", "# comment", "https://gitlab.com/a/b", "https://github.com/orgs/x", "not a url at all"])
def test_parse_rejects(raw):
    assert urls.parse(raw) is None


def test_read_urls_formats(tmp_path: Path):
    (tmp_path / "a.txt").write_text("https://github.com/a/b\n\nc/d\n")
    (tmp_path / "b.csv").write_text("name,url\nx,https://github.com/e/f\n")
    (tmp_path / "c.jsonl").write_text('{"repo_url": "https://github.com/g/h"}\n"i/j"\n')
    got = [urls.parse(u).key for f in ("a.txt", "b.csv", "c.jsonl") for u in urls.read_urls(tmp_path / f) if urls.parse(u)]
    assert got == ["a/b", "c/d", "e/f", "g/h", "i/j"]


def test_slug_mirrors_rust():
    # values from loop-defensive's own unit tests
    assert image_component("repo-local-.tmp2erstg-625b6ce4") == "repo-local-tmp2erstg-625b6ce4"
    assert image_component("socket.io-x__y") == "socket-io-x-y"
    assert task_slug("A" * 80) == "a" * 60
    assert task_slug(".-x-.") == "x"


def test_queue_lifecycle(tmp_path: Path):
    q = Queue(f"sqlite:///{tmp_path}/q.db")
    repos = [urls.parse(u) for u in ["a/b", "A/B", "c/d", "e/f"]]
    assert q.add_many(repos) == 3  # a/b and A/B are the same repo
    assert q.add_many(repos) == 0  # re-ingest is a no-op

    j1 = q.claim("w1", lease_seconds=100)
    j2 = q.claim("w2", lease_seconds=100)
    assert j1.repo_key == "a/b" and j2.repo_key == "c/d" and j1.attempts == 1
    q.finish(j1.id, "w1", "done", result={"ok": True})
    q.finish(j1.id, "w2", "failed")  # wrong worker: ignored
    assert q.counts() == {"done": 1, "running": 1, "pending": 1}

    # j2's worker dies: lease expires, job comes back, then fails after max attempts
    q._exec("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() - 1, j2.id))
    assert q.reap(max_attempts=2) == 1
    j2b = q.claim("w3", 100)
    assert j2b.repo_key == "c/d" and j2b.attempts == 2
    assert q.retry_or_fail(j2b, "w3", "boom", max_attempts=2) == "failed"
    assert q.requeue(("failed",)) == 1
    rows = list(q.iter_results("done"))
    assert rows[0]["result"] == {"ok": True}


def test_session_summary(tmp_path: Path):
    cfg = tmp_path / "loop" / "defensive-x" / "sessions"
    cfg.mkdir(parents=True)
    con = sqlite3.connect(cfg / "sessions.db")
    con.executescript(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, cwd TEXT, name TEXT, parent_session_id TEXT, active_leaf_id TEXT, created_at INTEGER NOT NULL);"
        "CREATE TABLE session_entries (session_id TEXT, entry_id TEXT, parent_id TEXT, entry_seq INTEGER, payload TEXT);"
    )
    con.execute("INSERT INTO sessions VALUES ('s1','/x',NULL,NULL,NULL,1)")
    payloads = [
        {"type": "message", "message": {"role": "assistant", "usage": {"input": 10, "output": 2, "reasoning": 1},
                                        "content": [{"type": "thinking", "thinking": "abc"}, {"type": "toolCall", "name": "t"}]}},
        {"type": "message", "message": {"role": "toolResult", "isError": True, "content": []}},
        {"type": "model_change"},
    ]
    for i, p in enumerate(payloads):
        con.execute("INSERT INTO session_entries VALUES ('s1',?,NULL,?,?)", (f"e{i}", i, json.dumps(p)))
    con.commit()
    con.close()
    s = session_capture.export(tmp_path / "loop", since=0, out=tmp_path / "s.jsonl.gz")
    assert s["turns"] == 1 and s["tool_calls"] == 1 and s["tool_errors"] == 1
    assert s["tokens"]["input"] == 10 and s["thinking_chars"] == 3 and s["session_ids"] == ["s1"]


def test_dotenv_inline_comments(tmp_path, monkeypatch):
    from vapt_pipeline.config import load_dotenv

    p = tmp_path / ".env"
    p.write_text("A_X=https://h.example   # note\nB_X='q # kept'\n# C_X=1\nD_X=plain\nE_X=     # empty, just a comment\n")
    for k in ("A_X", "B_X", "C_X", "D_X", "E_X"):
        monkeypatch.delenv(k, raising=False)
    load_dotenv(p)
    import os

    assert os.environ["A_X"] == "https://h.example" and os.environ["B_X"] == "q # kept"
    assert "C_X" not in os.environ and os.environ["D_X"] == "plain" and os.environ["E_X"] == ""


def test_tree_bytes_fetches_blobs_in_one_batch(tmp_path):
    """A blobless clone measures its tree; a repo whose blobs can't be fetched is unmeasurable (skipped)."""
    src = tmp_path / "src"
    src.mkdir()
    git = lambda *a, cwd=src: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True, text=True)
    git("init", "-q")
    for i in range(40):
        (src / f"f{i}.txt").write_text("x" * (100 + i))
    git("add", ".")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    git("config", "uploadpack.allowFilter", "true")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    bare = tmp_path / "bare"
    git("clone", "--bare", "--filter=blob:none", "-q", f"file://{src.as_posix()}", str(bare), cwd=tmp_path)
    sha = git("rev-parse", "HEAD", cwd=bare).stdout.strip()
    import os
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    assert _tree_bytes(bare, sha, env) == sum(100 + i for i in range(40))
    # Origin gone: the blobs can't be fetched, so the size is unknown rather than guessed.
    bare2 = tmp_path / "bare2"
    git("clone", "--bare", "--filter=blob:none", "-q", f"file://{src.as_posix()}", str(bare2), cwd=tmp_path)
    git("remote", "set-url", "origin", f"file://{(tmp_path / 'gone').as_posix()}", cwd=bare2)
    assert _tree_bytes(bare2, sha, env) is None
