"""Settings, all from the environment (a `.env` next to the CWD is loaded if present)."""
from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path


def load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal KEY=VALUE loader; existing env vars win."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if v[:1] in ("'", '"') and v[0] in v[1:]:
            v = v[1 : v.index(v[0], 1)]
        elif v.startswith("#"):  # `KEY=   # comment` is an empty value
            v = ""
        else:
            v = re.split(r"\s+#", v, maxsplit=1)[0].strip()
        os.environ.setdefault(k.strip(), v)


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _which(name: str, env: str) -> str:
    return os.environ.get(env) or shutil.which(name) or name


@dataclass
class Settings:
    # queue + storage
    queue_url: str = field(default_factory=lambda: os.environ.get("VAPT_QUEUE_URL", "sqlite:///data/queue.db"))
    data_dir: Path = field(default_factory=lambda: Path(os.environ.get("VAPT_DATA_DIR", "data")).resolve())

    # binaries built from saravanan-soket/loop@feat/defensive-rust
    defensive_bin: str = field(default_factory=lambda: _which("loop-defensive", "VAPT_DEFENSIVE_BIN"))
    loop_bin: str = field(default_factory=lambda: _which("loop", "VAPT_LOOP_BIN"))
    # Loop config with auth.json / providers; headless runs link it, never copy it.
    loop_agent_dir: Path = field(
        default_factory=lambda: Path(os.environ.get("LOOP_CODING_AGENT_DIR", Path.home() / ".loop" / "agent")).expanduser()
    )
    model: str | None = field(default_factory=lambda: os.environ.get("VAPT_MODEL") or None)
    provider: str | None = field(default_factory=lambda: os.environ.get("VAPT_PROVIDER") or None)

    # what to run per repo, in order
    stages: tuple[str, ...] = field(
        default_factory=lambda: tuple(s.strip() for s in os.environ.get("VAPT_STAGES", "patch,audit").split(",") if s.strip())
    )
    patch_timeout: int = field(default_factory=lambda: _int("VAPT_PATCH_TIMEOUT", 3600))
    audit_timeout: int = field(default_factory=lambda: _int("VAPT_AUDIT_TIMEOUT", 3600))
    clone_timeout: int = field(default_factory=lambda: _int("VAPT_CLONE_TIMEOUT", 300))
    max_repo_mb: int = field(default_factory=lambda: _int("VAPT_MAX_REPO_MB", 1024))
    # Loop gives up when the model sends no response headers for this long (long contexts need minutes).
    response_timeout_ms: int = field(default_factory=lambda: _int("VAPT_RESPONSE_TIMEOUT_MS", 600_000))
    # Re-run a stage that died on a model/transport error (Loop does not retry those mid-episode).
    stage_retries: int = field(default_factory=lambda: _int("VAPT_STAGE_RETRIES", 1))

    # queue behaviour
    max_attempts: int = field(default_factory=lambda: _int("VAPT_MAX_ATTEMPTS", 2))
    lease_seconds: int = field(default_factory=lambda: _int("VAPT_LEASE_SECONDS", 900))

    # capture
    save_sessions: bool = field(default_factory=lambda: os.environ.get("VAPT_SAVE_SESSIONS", "1") != "0")
    keep_workdir: bool = field(default_factory=lambda: os.environ.get("VAPT_KEEP_WORKDIR", "0") == "1")
    max_artifact_bytes: int = field(default_factory=lambda: _int("VAPT_MAX_ARTIFACT_BYTES", 2_000_000))

    # LLM judge: grades each stage's output and workflow. Same endpoint as the agent unless overridden.
    judge: bool = field(default_factory=lambda: os.environ.get("VAPT_JUDGE", "1") != "0")
    judge_model: str | None = field(default_factory=lambda: os.environ.get("VAPT_JUDGE_MODEL") or None)
    judge_provider: str | None = field(default_factory=lambda: os.environ.get("VAPT_JUDGE_PROVIDER") or None)
    judge_base_url: str | None = field(default_factory=lambda: os.environ.get("VAPT_JUDGE_BASE_URL") or None)
    judge_timeout: int = field(default_factory=lambda: _int("VAPT_JUDGE_TIMEOUT", 600))
    judge_max_chars: int = field(default_factory=lambda: _int("VAPT_JUDGE_MAX_CHARS", 120_000))
    judge_max_tokens: int = field(default_factory=lambda: _int("VAPT_JUDGE_MAX_TOKENS", 12_000))

    # Langfuse labels
    run_name: str = field(default_factory=lambda: os.environ.get("VAPT_RUN_NAME", "vapt"))
    trace_env: str = field(default_factory=lambda: os.environ.get("VAPT_TRACE_ENV", "vapt"))

    def __post_init__(self) -> None:
        normalize_langfuse_env()

    @property
    def results_dir(self) -> Path:
        return self.data_dir / "results"

    @property
    def workers_dir(self) -> Path:
        return self.data_dir / "workers"

    def stage_timeout(self, stage: str) -> int:
        return self.patch_timeout if stage == "patch" else self.audit_timeout


def normalize_langfuse_env() -> None:
    """Loop reads LANGFUSE_HOST; some of our .env files use LANGFUSE_BASE_URL. Accept both."""
    host = os.environ.get("LANGFUSE_HOST") or os.environ.get("LANGFUSE_BASE_URL")
    if host:
        os.environ["LANGFUSE_HOST"] = host
        os.environ.setdefault("LANGFUSE_BASE_URL", host)


def langfuse_configured() -> bool:
    return all(os.environ.get(k) for k in ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"))
