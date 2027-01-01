"""Sandbox stage: Run generated code in a Docker sandbox.

Provides Docker-based sandbox execution with resource limits:
- CPU limits
- Memory limits
- PID limits
- Time limits
- Read-only data mount
- Non-root user

Does NOT allow network access.

The actual Docker execution is framework-dependent; this module provides
the configuration and validation logic for sandbox runs.
"""

from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List, Optional, Any

from vdrp.schemas import (
    Field,
    FieldStatus,
    PaperSpec,
    Claim,
    ExecResult,
    RunState,
    AuditFinding,
    AuditReport,
)


# Sandbox configuration defaults
SANDBOX_DEFAULTS = {
    "cpu_limit": "0.5",  # 500ms period, limit to 1 CPU
    "memory_limit": "512m",  # 512 MB
    "pids_limit": 100,  # Limit PID namespace size
    "timeout": 60,  # seconds
    "user": "appuser",  # non-root user
    "readonly_mount": True,  # read-only data mount
    "network_disabled": True,  # no network access
}


def create_sandbox_config(
    code: str,
    working_dir: str = "/app",
    input_data: Optional[dict] = None,
    config_overrides: Optional[dict] = None,
) -> dict:
    """Create a sandbox configuration dict for Docker execution.

    Returns a config dict that can be passed to Docker API or a
    sandbox runner. Does not actually start Docker.
    """
    config = dict(SANDBOX_DEFAULTS)

    if config_overrides:
        config.update(config_overrides)

    # Set working directory
    config["working_dir"] = working_dir

    # Prepare code file
    if code:
        # Write code to a temporary file
        code_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, dir=working_dir
        )
        code_file.write(code)
        code_file.close()
        config["code_file"] = code_file.name

    # Prepare input data
    if input_data:
        input_file = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False, dir=working_dir
        )
        json.dump(input_data, input_file)
        input_file.close()
        config["input_file"] = input_file.name

    return config


def validate_sandbox_config(config: dict) -> List[str]:
    """Validate a sandbox configuration dict.

    Returns a list of error messages; empty list means valid.
    """
    errors: List[str] = []

    # Check required fields
    if "cpu_limit" not in config:
        errors.append("Missing cpu_limit in sandbox config")
    if "memory_limit" not in config:
        errors.append("Missing memory_limit in sandbox config")
    if "timeout" not in config:
        errors.append("Missing timeout in sandbox config")

    # Validate CPU limit format
    cpu_limit = config.get("cpu_limit", "")
    if cpu_limit and not cpu_limit.replace(".", "").isdigit():
        errors.append(f"Invalid cpu_limit format: {cpu_limit}")

    # Validate memory limit format
    memory_limit = config.get("memory_limit", "")
    if memory_limit and not isinstance(memory_limit, str):
        errors.append(f"Invalid memory_limit format: {memory_limit}")

    # Validate timeout
    timeout = config.get("timeout", 0)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        errors.append(f"Invalid timeout value: {timeout}")

    # Validate user
    user = config.get("user", "")
    if not user:
        errors.append("Missing user in sandbox config")

    return errors


def exec_in_sandbox(state: RunState) -> RunState:
    """Sandbox stage: configure sandbox for code execution.

    Updates state with sandbox configuration.
    In a real implementation, this would invoke Docker with the configured limits.

    Returns the RunState with sandbox configuration stored.
    """
    # Get the generated code from state
    generated_code = state.generated_code or ""

    # Create sandbox configuration
    config = create_sandbox_config(
        code=generated_code,
        working_dir="/tmp/sandbox",
    )

    # Validate the configuration
    errors = validate_sandbox_config(config)
    if errors:
        state.error = f"Sandbox config validation errors: {'; '.join(errors)}"
        return state

    # Store sandbox configuration in state
    if state.exec_result is None:
        state.exec_result = ExecResult(exit_code=0, logs="", runtime=0.0, metrics={})

    # Mark sandbox config as stored
    state.exec_result.metrics["sandbox_config"] = {
        "cpu_limit": config.get("cpu_limit"),
        "memory_limit": config.get("memory_limit"),
        "timeout": config.get("timeout"),
        "user": config.get("user"),
    }

    state.error = None
    return state