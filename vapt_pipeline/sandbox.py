"""Per-worker isolation, the pre-clone, and podman cleanup.

loop-defensive keeps state under `$HOME/.cache/defensive` (bare clones, and the
headless Loop config dir `loop/<workflow>-<UTC second>`) and under
`$DEFENSIVE_RUNS`. Two workers sharing a HOME would collide on that
second-resolution config dir, so each worker gets its own HOME. Podman storage
stays shared (XDG_DATA_HOME / XDG_CONFIG_HOME point at the real home) so base
images are pulled once per host, not once per worker.

The repo is cloned here, as a blobless bare clone, at exactly the path
loop-defensive's `clone_bare` uses. Both /patch and /audit then reuse it, so
they analyze the same commit and the network clone happens once, in a step we
can time, size-check and trace.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Settings
from .urls import Repo


class CloneError(Exception):
    def __init__(self, msg: str, permanent: bool):
        super().__init__(msg)
        self.permanent = permanent


@dataclass
class WorkerSandbox:
    worker_id: str
    settings: Settings

    @property
    def root(self) -> Path:
        return self.settings.workers_dir / self.worker_id

    @property
    def home(self) -> Path:
        return self.root / "home"

    @property
    def cache(self) -> Path:
        return self.home / ".cache" / "defensive"

    def job_dir(self, job_id: int) -> Path:
        return self.root / "jobs" / str(job_id)

    def prepare(self) -> None:
        self.home.mkdir(parents=True, exist_ok=True)
        gitconfig = self.home / ".gitconfig"
        if not gitconfig.exists():
            # Never prompt for credentials on private/deleted repos; fail fast instead.
            gitconfig.write_text("[credential]\n\thelper =\n[core]\n\taskPass =\n")
        self._prepare_loop_agent_dir()

    @property
    def loop_agent_dir(self) -> Path:
        return self.root / "loop-agent"

    def _prepare_loop_agent_dir(self) -> None:
        """A Loop config dir for this worker: the user's settings.json with pipeline overrides,
        and links to their auth/model files. loop-defensive copies `responseHeaderTimeoutMs` from here."""
        base, dst = self.settings.loop_agent_dir, self.loop_agent_dir
        dst.mkdir(parents=True, exist_ok=True)
        try:
            cfg = json.loads((base / "settings.json").read_text())
        except (OSError, json.JSONDecodeError):
            cfg = {}
        cfg["responseHeaderTimeoutMs"] = self.settings.response_timeout_ms
        (dst / "settings.json").write_text(json.dumps(cfg, indent=2))
        for name in ("auth.json", "models.json", "models-store.json"):
            src, link = base / name, dst / name
            if src.exists() and not link.is_symlink():
                link.unlink(missing_ok=True)
                link.symlink_to(src)

    def env(self, job_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
        real_home = Path.home()
        env = dict(os.environ)
        env.update(
            HOME=str(self.home),
            XDG_DATA_HOME=os.environ.get("XDG_DATA_HOME", str(real_home / ".local" / "share")),
            XDG_CONFIG_HOME=os.environ.get("XDG_CONFIG_HOME", str(real_home / ".config")),
            LOOP_CODING_AGENT_DIR=str(self.loop_agent_dir),
            DEFENSIVE_RUNS=str(job_dir / "runs"),
            GIT_TERMINAL_PROMPT="0",
        )
        env.update(extra or {})
        return env

    # -- clone -------------------------------------------------------------
    def bare_path(self, repo: Repo) -> Path:
        return self.cache / "git" / f"{repo.owner}__{repo.name}"

    def clone(self, repo: Repo, job_dir: Path) -> dict:
        """Blobless bare clone into loop-defensive's cache. Returns {sha, default_branch, bytes, secs}."""
        dst = self.bare_path(repo)
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        dst.parent.mkdir(parents=True, exist_ok=True)
        env = self.env(job_dir)
        t0 = time.time()
        r = _run(
            ["git", "clone", "--bare", "--filter=blob:none", "--quiet", repo.clone_url, str(dst)],
            env=env, timeout=self.settings.clone_timeout,
        )
        if r.returncode != 0:
            err = (r.stderr or "").strip()[-800:]
            # A blobless clone that takes longer than the timeout is a huge history: retrying won't help.
            permanent = r.returncode == 124 or bool(
                re.search(r"not found|Repository not found|could not read Username|access denied|DMCA|disabled", err, re.I)
            )
            shutil.rmtree(dst, ignore_errors=True)
            raise CloneError(f"git clone failed: {err or r.returncode}", permanent=permanent)
        ref = repo.ref or "HEAD"
        sha = _run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=dst, env=env, timeout=60)
        if sha.returncode != 0:
            raise CloneError("empty repository (no commits)", permanent=True)
        branch = _run(["git", "symbolic-ref", "--short", "HEAD"], cwd=dst, env=env, timeout=60).stdout.strip()
        # Size of the tree at HEAD (blobs are fetched lazily, so ask for sizes, not content).
        size = _tree_bytes(dst, sha.stdout.strip(), env)
        if size is None:
            # ls-tree -l fetches every blob's size; when that can't finish, the tree is too big to
            # check, and such repos (game engines, kernels) fill the worker's disk. Skip, don't guess.
            shutil.rmtree(dst, ignore_errors=True)
            raise CloneError("repo tree size could not be measured in time (too many files)", permanent=True)
        if size > self.settings.max_repo_mb * 1024 * 1024:
            raise CloneError(f"repo tree is {size // (1024 * 1024)} MB > VAPT_MAX_REPO_MB={self.settings.max_repo_mb}", permanent=True)
        return {"sha": sha.stdout.strip(), "default_branch": branch, "tree_bytes": size, "secs": round(time.time() - t0, 2)}

    # -- cleanup -----------------------------------------------------------
    def cleanup(self, repo: Repo, job_dir: Path) -> None:
        """Remove the job's run dirs, Loop configs, clone, and any podman leftovers for this repo."""
        remove_podman_leftovers(repo, self.env(job_dir))
        if not self.settings.keep_workdir:
            shutil.rmtree(job_dir, ignore_errors=True)
            shutil.rmtree(self.cache / "loop", ignore_errors=True)
            shutil.rmtree(self.bare_path(repo), ignore_errors=True)
            shutil.rmtree(self.cache / "hidden", ignore_errors=True)


def _run(argv: list[str], *, env: dict, timeout: int, cwd: Path | None = None) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(argv, 124, "", f"timed out after {timeout}s")


def _tree_bytes(bare: Path, sha: str, env: dict, fetch_timeout: int = 300) -> int | None:
    """Total size of the files at `sha`, or None when it can't be measured in time.

    In a blobless clone `ls-tree -l` fetches each missing blob on its own, one round trip per
    file, so a repo with a few thousand files never finished. Fetch the tree's blobs in one
    batch first (the agent checks them out anyway); then `ls-tree -l` is local.
    """
    names = _run(["git", "ls-tree", "-r", "--full-tree", sha], cwd=bare, env=env, timeout=120)
    if names.returncode != 0:
        return None
    blobs = [p[2] for p in (line.split(None, 3) for line in names.stdout.splitlines()) if len(p) >= 3 and p[1] == "blob"]
    if blobs:
        try:
            fetch = subprocess.run(
                ["git", "-c", "fetch.negotiationAlgorithm=noop", "fetch", "origin", "--no-tags", "--no-write-fetch-head",
                 "--recurse-submodules=no", "--filter=blob:none", "--stdin"],
                cwd=bare, env=env, input=("\n".join(blobs) + "\n").encode(), capture_output=True, timeout=fetch_timeout,
            )
        except subprocess.TimeoutExpired:
            return None
        if fetch.returncode != 0:
            return None
    r = _run(["git", "ls-tree", "-r", "-l", "--full-tree", sha], cwd=bare, env=env, timeout=120)
    if r.returncode != 0:
        return None
    total = 0
    for line in r.stdout.splitlines():
        parts = line.split(None, 4)
        if len(parts) >= 4 and parts[3].isdigit():
            total += int(parts[3])
    return total


def image_component(name: str) -> str:
    """Mirror of loop-defensive sandbox::image_component."""
    out = ""
    for c in name.lower():
        if c.isascii() and c.isalnum():
            out += c
        elif out and not out.endswith("-"):
            out += "-"
    return out.rstrip("-") or "task"


def remove_podman_leftovers(repo: Repo, env: dict) -> None:
    """loop-defensive removes its containers on drop, but not when its process is killed on timeout.

    Names it uses: containers `defensive-<slug>-<ts>`, `defaudit-<slug>-<ts>`,
    `defaudit-base-<slug>-<ts>`; images `localhost/defensive-repo-<slug>`,
    `localhost/defensive-audit-<slug>`.
    """
    if not shutil.which("podman"):
        return
    patch_slug, audit_slug = task_slug(repo.slug), repo.slug.lower()
    stamp = r"-\d{8}t\d{6}z$"
    name_re = re.compile(
        rf"^(defensive-{re.escape(patch_slug)}|(defaudit|defaudit-base)-{re.escape(audit_slug)}){stamp}"
    )
    ps = _run(["podman", "ps", "-a", "--format", "json"], env=env, timeout=60)
    try:
        containers = json.loads(ps.stdout or "[]")
    except json.JSONDecodeError:
        containers = []
    names = [n for c in containers for n in (c.get("Names") or []) if name_re.match(n)]
    if names:
        _run(["podman", "rm", "-f", "-t", "0", *names], env=env, timeout=120)
    for tag in (
        f"localhost/defensive-{image_component('repo-' + patch_slug)}:latest",
        f"localhost/defensive-audit-{image_component(audit_slug)}:latest",
    ):
        _run(["podman", "rmi", "-f", tag], env=env, timeout=120)


def task_slug(s: str) -> str:
    """Mirror of loop-defensive task::slug (the /patch run slug)."""
    s = re.sub(r"[^a-z0-9_.-]+", "-", s.lower()).strip("-.")[:60]
    return s or "repo"


def gc_grade_containers(max_age_s: int) -> int:
    """`defensive-grade-<random>` containers can't be tied to a repo; remove ones older than any job could be."""
    if not shutil.which("podman"):
        return 0
    ps = _run(["podman", "ps", "-a", "--format", "json"], env=dict(os.environ), timeout=60)
    try:
        containers = json.loads(ps.stdout or "[]")
    except json.JSONDecodeError:
        return 0
    now = time.time()
    old = [
        n for c in containers for n in (c.get("Names") or [])
        if n.startswith(("defensive-", "defaudit-")) and now - float(c.get("Created", now)) > max_age_s
    ]
    if old:
        _run(["podman", "rm", "-f", "-t", "0", *old], env=dict(os.environ), timeout=300)
    return len(old)


def kill_group(proc: subprocess.Popen) -> None:
    """Kill loop-defensive, loop and the MCP server together (they share our new session)."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
