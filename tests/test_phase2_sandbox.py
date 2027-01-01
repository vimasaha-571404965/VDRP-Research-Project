"""Phase 2 tests: Docker sandbox command hardening, no-host-fallback, timeout, and live Iris checks."""

from __future__ import annotations

import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from sklearn.datasets import load_iris

from vdrp.config import VdrpConfig
from vdrp.db import create_run, get_attempts, init_db
from vdrp.sandbox.docker_runner import build_docker_command, check_docker, run_in_docker

IRIS_MODEL_CODE = """
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(seed: int):
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=seed)),
    ])
"""


def _write_iris_csv(path: Path) -> Path:
    load_iris(as_frame=True).frame.to_csv(path, index=False)
    return path


def test_build_docker_command_enforces_all_isolation_flags(tmp_path: Path):
    cmd = build_docker_command(
        container_name="vdrp-test",
        code_dir=tmp_path / "code",
        data_dir=tmp_path / "data",
        out_dir=tmp_path / "out",
        target="target",
        image="vdrp-sandbox",
        cpus="2",
        memory="2g",
        pids_limit=256,
        env={"VDRP_SEEDS": "0,1,2,3,4"},
    )
    assert "--network" in cmd and cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert "--tmpfs" in cmd and cmd[cmd.index("--tmpfs") + 1] == "/tmp"
    assert "--cap-drop" in cmd and cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert "--security-opt" in cmd and cmd[cmd.index("--security-opt") + 1] == "no-new-privileges"
    assert cmd[cmd.index("--cpus") + 1] == "2"
    assert cmd[cmd.index("--memory") + 1] == "2g"
    assert cmd[cmd.index("--pids-limit") + 1] == "256"
    assert any("target=/code,readonly" in part for part in cmd)
    assert any("target=/data,readonly" in part for part in cmd)
    assert any("target=/out" in part and "readonly" not in part for part in cmd)
    assert cmd[-2:] == ["vdrp-sandbox", "target"]


def test_missing_docker_fails_cleanly_without_host_execution(tmp_path: Path):
    marker = tmp_path / "host_ran.txt"
    code = tmp_path / "model_code.py"
    code.write_text(
        f"from pathlib import Path\nPath(r'{marker}').write_text('LEAKED')\n"
        "def build_pipeline(seed):\n    return None\n",
        encoding="utf-8",
    )
    data = _write_iris_csv(tmp_path / "iris.csv")

    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-nodocker", "hash", "unattended")

    with patch("vdrp.sandbox.docker_runner.subprocess.run", side_effect=FileNotFoundError("docker")):
        res = run_in_docker(code, data, "target", db_path=db_path, run_id="run-nodocker", attempt_n=1)

    assert res.ok is False
    assert "no host fallback" in res.error.lower()
    assert not marker.exists(), "Generated code MUST NEVER run on the host!"
    attempts = get_attempts(db_path, "run-nodocker")
    assert len(attempts) == 1
    assert attempts[0]["n"] == 1


def test_timeout_kills_container_and_records_attempt(tmp_path: Path):
    code = tmp_path / "model_code.py"
    code.write_text("while True:\n    pass\n", encoding="utf-8")
    data = _write_iris_csv(tmp_path / "iris.csv")
    db_path = init_db(tmp_path / "vdrp.db")
    create_run(db_path, "run-timeout", "hash", "unattended")

    killed_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=3)
        killed_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    with patch("vdrp.sandbox.docker_runner.subprocess.run", side_effect=fake_run):
        res = run_in_docker(
            code,
            data,
            "target",
            timeout=3,
            db_path=db_path,
            run_id="run-timeout",
            attempt_n=1,
        )

    assert res.ok is False
    assert res.timed_out is True
    assert len(killed_cmds) == 1 and killed_cmds[0][:2] == ["docker", "kill"]
    assert len(get_attempts(db_path, "run-timeout")) == 1


def test_check_docker_handles_missing_cli():
    with patch("vdrp.sandbox.docker_runner.subprocess.run", side_effect=FileNotFoundError("docker")):
        status = check_docker(config=VdrpConfig())
    assert status.available is False
    assert status.error is not None and "Docker CLI" in status.error


def test_live_docker_iris_offline_and_security(tmp_path: Path):
    status = check_docker()
    if not status.available:
        pytest.skip(f"Docker unavailable: {status.error}")

    data = _write_iris_csv(tmp_path / "iris.csv")

    # 1. Valid Iris pipeline runs offline and produces real percentage metrics
    iris_code = tmp_path / "iris_model.py"
    iris_code.write_text(IRIS_MODEL_CODE, encoding="utf-8")
    res = run_in_docker(iris_code, data, "target", timeout=60)
    assert res.ok is True, f"Iris sandbox failed: {res.error}"
    assert res.metrics is not None
    assert 80.0 <= res.metrics["mean"] <= 100.0
    assert len(res.metrics["scores"]) == 5

    # 2. Infinite loop is killed cleanly on timeout
    loop_code = tmp_path / "loop_model.py"
    loop_code.write_text("while True:\n    pass\n", encoding="utf-8")
    loop_res = run_in_docker(loop_code, data, "target", timeout=4)
    assert loop_res.ok is False
    assert loop_res.timed_out is True

    # 3. Network access is blocked inside the container
    net_code = tmp_path / "net_model.py"
    net_code.write_text(
        "import urllib.request\n"
        "urllib.request.urlopen('https://example.com', timeout=3)\n"
        "def build_pipeline(seed):\n    return None\n",
        encoding="utf-8",
    )
    net_res = run_in_docker(net_code, data, "target", timeout=30)
    assert net_res.ok is False
    assert net_res.exit_code != 0

    # 4. Container runs as non-root UID 1000
    uid_code = tmp_path / "uid_model.py"
    uid_code.write_text(
        "import os\n"
        "uid = os.getuid()\n"
        "assert uid != 0, f'Must not run as root (uid={uid})'\n"
        "raise RuntimeError(f'NON_ROOT_UID={uid}')\n",
        encoding="utf-8",
    )
    uid_res = run_in_docker(uid_code, data, "target", timeout=30)
    assert uid_res.ok is False
    assert "NON_ROOT_UID=1000" in uid_res.error
