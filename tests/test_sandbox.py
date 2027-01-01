"""Tests for milestone 3: Sandbox stage."""

import pytest
import os
import tempfile
from unittest.mock import patch

from vdrp.schemas import ExecResult, PaperSpec, RunState
from vdrp.sandbox.runner import create_sandbox_config, validate_sandbox_config


def test_create_sandbox_config_basic():
    """Basic sandbox config creation (mocked file creation)."""
    with patch("tempfile.NamedTemporaryFile") as mock_ntf:
        # Mock the temporary file to return a known path
        mock_file = tempfile.mktemp(suffix=".py")
        mock_ntf.return_value.__enter__ = lambda self: mock_file
        mock_ntf.return_value.__exit__ = lambda self, *args: None

        config = create_sandbox_config(
            code="print('hello')",
            working_dir="/app",
        )
        assert "cpu_limit" in config
        assert "memory_limit" in config
        assert "timeout" in config
        assert "user" in config
        assert config["working_dir"] == "/app"


def test_create_sandbox_config_with_overrides():
    """Sandbox config with overrides (mocked file creation)."""
    with patch("tempfile.NamedTemporaryFile") as mock_ntf:
        mock_file = tempfile.mktemp(suffix=".py")
        mock_ntf.return_value.__enter__ = lambda self: mock_file
        mock_ntf.return_value.__exit__ = lambda self, *args: None

        config = create_sandbox_config(
            code="import numpy; print(numpy.__version__)",
            config_overrides={"cpu_limit": "1.0", "memory_limit": "1g"},
        )
        assert config["cpu_limit"] == "1.0"
        assert config["memory_limit"] == "1g"


def test_validate_sandbox_config_valid():
    """Valid sandbox config passes validation."""
    config = {
        "cpu_limit": "0.5",
        "memory_limit": "512m",
        "pids_limit": 100,
        "timeout": 60,
        "user": "appuser",
        "readonly_mount": True,
        "network_disabled": True,
        "working_dir": "/app",
    }
    errors = validate_sandbox_config(config)
    assert errors == []


def test_validate_sandbox_config_missing_fields():
    """Missing required fields fail validation."""
    config = {"cpu_limit": "0.5"}  # Missing required fields
    errors = validate_sandbox_config(config)
    assert any("memory_limit" in e for e in errors)
    assert any("timeout" in e for e in errors)
    assert any("user" in e for e in errors)


def test_validate_sandbox_config_invalid_cpu():
    """Invalid CPU limit format fails validation."""
    config = {
        "cpu_limit": "invalid",
        "memory_limit": "512m",
        "timeout": 60,
        "user": "appuser",
    }
    errors = validate_sandbox_config(config)
    assert any("cpu_limit" in e for e in errors)


def test_validate_sandbox_config_invalid_timeout():
    """Invalid timeout fails validation."""
    config = {
        "cpu_limit": "0.5",
        "memory_limit": "512m",
        "timeout": -1,
        "user": "appuser",
    }
    errors = validate_sandbox_config(config)
    assert any("timeout" in e for e in errors)


def test_exec_result_creation():
    """ExecResult can be created with defaults."""
    result = ExecResult()
    assert result.exit_code == 0
    assert result.logs == ""
    assert result.runtime == 0.0
    assert result.metrics == {}


def exec_in_sandbox_basic():
    """Basic sandbox integration with RunState."""
    state = RunState(
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=42,
        ),
    )

    # Add generated code
    state.generated_code = "print('hello from sandbox')"

    # Run sandbox stage
    result = exec_in_sandbox(state)

    # Should have exec_result stored
    assert result.exec_result is not None
    assert result.exec_result.metrics is not None
    # Should have sandbox config stored in metrics
    assert "sandbox_config" in result.exec_result.metrics