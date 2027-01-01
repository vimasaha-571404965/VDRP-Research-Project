"""Tests for milestone 4: Code Generation stage."""

import os
import tempfile

from vdrp.schemas import PaperSpec, RunState
from vdrp.stages.codegen.generator import (
    generate_data_py,
    generate_model_py,
    generate_evaluate_py,
    generate_main_py,
    generate_requirements_txt,
    write_generated_files,
)


def test_generate_data_py():
    """Generate data.py with PaperSpec values."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
        split="train/test",
    )

    content = generate_data_py(spec)
    assert "classification" in content
    assert "iris" in content
    assert "accuracy" in content
    assert "42" in content
    assert "train/test" in content


def test_generate_model_py():
    """Generate model.py with PaperSpec values."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    content = generate_model_py(spec)
    assert "logistic regression" in content
    assert "42" in content


def test_generate_evaluate_py():
    """Generate evaluate.py with PaperSpec values."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    content = generate_evaluate_py(spec)
    assert "accuracy" in content
    assert "42" in content


def test_generate_main_py():
    """Generate main.py with PaperSpec values."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    content = generate_main_py(spec)
    assert "classification" in content
    assert "iris" in content
    assert "logistic regression" in content
    assert "42" in content


def test_generate_requirements_txt():
    """Generate requirements.txt."""
    content = generate_requirements_txt()
    assert "numpy" in content
    assert "pandas" in content
    assert "scikit-learn" in content


def test_write_generated_files():
    """Write generated files to disk and verify."""
    spec = PaperSpec(
        task="classification",
        dataset="iris",
        metric="accuracy",
        model="logistic regression",
        seed=42,
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        files = write_generated_files(spec, output_dir=tmpdir)

        # Verify all files were created
        expected_files = ["data.py", "model.py", "evaluate.py", "main.py", "requirements.txt"]
        for f in expected_files:
            filepath = os.path.join(tmpdir, f)
            assert os.path.exists(filepath), f"Expected file {f} not created"

            # Verify non-empty content
            with open(filepath) as fh:
                content = fh.read()
                assert len(content) > 0, f"File {f} is empty"


def test_run_codegen_stage():
    """Code generation stage integration with RunState."""
    from vdrp.stages.codegen.generator import run as codegen_run

    state = RunState(
        spec=PaperSpec(
            task="classification",
            dataset="iris",
            metric="accuracy",
            model="logistic regression",
            seed=42,
        ),
    )

    result = codegen_run(state)

    # Should have generated code stored
    assert result.generated_code is not None
    assert "Generated" in result.generated_code
    assert "data.py" in result.generated_code
    assert "model.py" in result.generated_code
    assert "evaluate.py" in result.generated_code
    assert "main.py" in result.generated_code
    assert "requirements.txt" in result.generated_code

    # Should have no error
    assert result.error is None