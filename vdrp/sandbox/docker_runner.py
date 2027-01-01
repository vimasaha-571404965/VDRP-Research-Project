"""Stage 6: run model_code.py inside a locked-down Docker container.

Non-Negotiable Rule 1 / 5:
- Generated code ONLY ever executes inside Docker. There is NO host fallback.
- If Docker or the sandbox image is unavailable, fail cleanly with a clear message.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from vdrp.config import VdrpConfig, load_config
from vdrp.db import log_attempt

logger = logging.getLogger(__name__)


class DockerStatus(BaseModel):
    """Availability check result for Docker and the vdrp-sandbox image."""

    available: bool
    image: str
    server_version: str | None = None
    image_present: bool = False
    error: str | None = None


class SandboxResult(BaseModel):
    """Structured result of one Docker sandbox execution."""

    ok: bool
    exit_code: int | None = None
    stdout: str = ""
    stderr: str = ""
    error: str = ""
    metrics: dict[str, Any] | None = None
    duration_s: float = 0.0
    timed_out: bool = False
    command: list[str] = Field(default_factory=list)


def _error_tail(text: str, max_lines: int = 40) -> str:
    return "\n".join(text.splitlines()[-max_lines:])


def check_docker(image: str | None = None, *, config: VdrpConfig | None = None) -> DockerStatus:
    """Verify Docker CLI, daemon, and prebuilt sandbox image are available."""
    cfg = config or load_config()
    target_image = image or cfg.sandbox_image

    try:
        info = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=15,
        )
    except FileNotFoundError:
        return DockerStatus(
            available=False,
            image=target_image,
            error="Docker CLI not found. Install and start Docker Desktop first.",
        )
    except subprocess.TimeoutExpired:
        return DockerStatus(
            available=False,
            image=target_image,
            error="Timed out waiting for Docker daemon. Ensure Docker Desktop is running.",
        )

    if info.returncode != 0:
        msg = _error_tail(info.stderr or info.stdout) or "Docker daemon is not running."
        return DockerStatus(available=False, image=target_image, error=msg)

    server_version = info.stdout.strip()
    img = subprocess.run(
        ["docker", "image", "inspect", target_image],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if img.returncode != 0:
        return DockerStatus(
            available=False,
            image=target_image,
            server_version=server_version,
            image_present=False,
            error=(
                f"Docker image '{target_image}' not found. "
                f"Build it with: docker build -t {target_image} sandbox/"
            ),
        )

    return DockerStatus(
        available=True,
        image=target_image,
        server_version=server_version,
        image_present=True,
    )


def build_docker_command(
    *,
    container_name: str,
    code_dir: Path,
    data_dir: Path,
    out_dir: Path,
    target: str,
    image: str,
    cpus: str,
    memory: str,
    pids_limit: int,
    env: dict[str, str] | None = None,
) -> list[str]:
    """Construct the locked-down `docker run` command list."""
    cmd = [
        "docker", "run", "--rm", "--name", container_name,
        "--network", "none",
        "--cpus", str(cpus),
        "--memory", str(memory),
        "--pids-limit", str(pids_limit),
        "--read-only",
        "--tmpfs", "/tmp",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--mount", f"type=bind,source={code_dir},target=/code,readonly",
        "--mount", f"type=bind,source={data_dir},target=/data,readonly",
        "--mount", f"type=bind,source={out_dir},target=/out",
    ]
    for key, val in (env or {}).items():
        cmd.extend(["-e", f"{key}={val}"])
    cmd.extend([image, target])
    return cmd


def run_in_docker(
    model_code: Path | str,
    data_csv: Path | str,
    target: str,
    *,
    config: VdrpConfig | None = None,
    timeout: int | None = None,
    seeds: list[int] | None = None,
    test_size: float | None = None,
    metric: str = "accuracy",
    averaging: str | None = None,
    db_path: Path | str | None = None,
    run_id: str | None = None,
    attempt_n: int = 1,
    diff: str = "",
) -> SandboxResult:
    """Execute model_code.py inside Docker with strict isolation. Never runs on host."""
    cfg = config or load_config()
    code_path = Path(model_code)
    data_path = Path(data_csv)
    eff_timeout = timeout if timeout is not None else cfg.sandbox_timeout_s
    eff_seeds = seeds if seeds is not None else cfg.default_seeds
    eff_test_size = test_size if test_size is not None else cfg.default_test_size

    if not code_path.exists():
        return SandboxResult(ok=False, error=f"Model code file not found: {code_path}")
    if not data_path.exists():
        return SandboxResult(ok=False, error=f"Dataset CSV not found: {data_path}")

    code_text = code_path.read_text(encoding="utf-8")
    env = {
        "VDRP_SEEDS": ",".join(str(s) for s in eff_seeds),
        "VDRP_TEST_SIZE": str(eff_test_size),
        "VDRP_METRIC": metric,
    }
    if averaging:
        env["VDRP_AVERAGING"] = averaging

    started = time.monotonic()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        code_dir, data_dir, out_dir = (tmp_path / n for n in ("code", "data", "out"))
        for folder in (code_dir, data_dir, out_dir):
            folder.mkdir()
        try:
            out_dir.chmod(0o777)  # lets non-root UID 1000 write on Linux bind mounts
            tmp_path.chmod(0o755)
        except OSError as exc:
            logger.warning("Could not chmod sandbox mount dir %s: %s", tmp_path, exc)

        shutil.copy2(code_path, code_dir / "model_code.py")
        shutil.copy2(data_path, data_dir / "data.csv")

        name = f"vdrp-{uuid.uuid4().hex[:8]}"
        command = build_docker_command(
            container_name=name,
            code_dir=code_dir,
            data_dir=data_dir,
            out_dir=out_dir,
            target=target,
            image=cfg.sandbox_image,
            cpus=cfg.sandbox_cpus,
            memory=cfg.sandbox_memory,
            pids_limit=cfg.sandbox_pids_limit,
            env=env,
        )

        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=eff_timeout)
        except FileNotFoundError:
            result = SandboxResult(
                ok=False,
                error="Docker CLI not found. Cannot run generated code without Docker (no host fallback).",
                duration_s=time.monotonic() - started,
                command=command,
            )
            _record_attempt(db_path, run_id, attempt_n, code_text, diff, result)
            return result
        except subprocess.TimeoutExpired as exc:
            subprocess.run(["docker", "kill", name], capture_output=True)
            result = SandboxResult(
                ok=False,
                stdout=(exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
                stderr=(exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")),
                error=f"Timed out after {eff_timeout} s (container killed).",
                duration_s=time.monotonic() - started,
                timed_out=True,
                command=command,
            )
            _record_attempt(db_path, run_id, attempt_n, code_text, diff, result)
            return result

        duration_s = time.monotonic() - started
        metrics_file = out_dir / "metrics.json"
        if done.returncode != 0 or not metrics_file.exists():
            err_tail = _error_tail(done.stderr or done.stdout or "Container exited without metrics.json.")
            result = SandboxResult(
                ok=False,
                exit_code=done.returncode,
                stdout=done.stdout,
                stderr=done.stderr,
                error=err_tail,
                duration_s=duration_s,
                command=command,
            )
            _record_attempt(db_path, run_id, attempt_n, code_text, diff, result)
            return result

        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            result = SandboxResult(
                ok=False,
                exit_code=done.returncode,
                stdout=done.stdout,
                stderr=done.stderr,
                error=f"Invalid metrics.json produced by harness: {exc}",
                duration_s=duration_s,
                command=command,
            )
            _record_attempt(db_path, run_id, attempt_n, code_text, diff, result)
            return result

        result = SandboxResult(
            ok=True,
            exit_code=done.returncode,
            stdout=done.stdout,
            stderr=done.stderr,
            metrics=metrics,
            duration_s=duration_s,
            command=command,
        )
        _record_attempt(db_path, run_id, attempt_n, code_text, diff, result)
        return result


def _record_attempt(
    db_path: Path | str | None,
    run_id: str | None,
    attempt_n: int,
    code_text: str,
    diff: str,
    result: SandboxResult,
) -> None:
    if db_path is None or run_id is None:
        return
    log_attempt(
        db_path,
        run_id,
        attempt_n,
        code_text,
        diff=diff,
        exit_code=result.exit_code,
        stdout=result.stdout,
        stderr=result.stderr or result.error,
        metrics=result.metrics,
        duration=result.duration_s,
    )
