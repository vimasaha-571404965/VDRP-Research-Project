"""Stage 6: run model_code.py inside a locked-down Docker container."""
import json
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

IMAGE = "vdrp-sandbox"


def run_in_docker(model_code: Path, data_csv: Path, target: str,
                  timeout: int = 300) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        code_dir, data_dir, out_dir = (Path(tmp) / n for n in ("code", "data", "out"))
        for folder in (code_dir, data_dir, out_dir):
            folder.mkdir()
        out_dir.chmod(0o777)  # lets the non-root container user write on Linux
        Path(tmp).chmod(0o755)
        shutil.copy(model_code, code_dir / "model_code.py")
        shutil.copy(data_csv, data_dir / "data.csv")

        name = f"vdrp-{uuid.uuid4().hex[:8]}"
        command = [
            "docker", "run", "--rm", "--name", name,
            "--network", "none",
            "--cpus", "2", "--memory", "2g", "--pids-limit", "256",
            "--read-only", "--tmpfs", "/tmp",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,source={code_dir},target=/code,readonly",
            "--mount", f"type=bind,source={data_dir},target=/data,readonly",
            "--mount", f"type=bind,source={out_dir},target=/out",
            IMAGE, target,
        ]
        try:
            done = subprocess.run(command, capture_output=True, text=True,
                                  timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", name], capture_output=True)
            return {"ok": False, "error": f"Timed out after {timeout} s"}

        metrics_file = out_dir / "metrics.json"
        if done.returncode != 0 or not metrics_file.exists():
            tail = "\n".join(done.stderr.splitlines()[-40:])
            return {"ok": False, "error": tail}
        return {"ok": True, "metrics": json.loads(metrics_file.read_text())}
