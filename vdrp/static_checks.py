"""Stage 5 static safety checks for generated model_code.py (AST allowlist)."""

from __future__ import annotations

import ast
from pydantic import BaseModel, Field

ALLOWED_IMPORT_ROOTS: frozenset[str] = frozenset({
    "__future__",
    "collections",
    "functools",
    "imblearn",
    "itertools",
    "math",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "typing",
    "xgboost",
})

ALLOWED_IMPORT_LIST: list[str] = sorted(ALLOWED_IMPORT_ROOTS - {"__future__"})

FORBIDDEN_CALL_NAMES: frozenset[str] = frozenset({
    "__import__",
    "compile",
    "eval",
    "exec",
    "input",
    "open",
})

FORBIDDEN_ATTR_CALLS: frozenset[str] = frozenset({
    "Popen",
    "popen",
    "read_csv",
    "read_excel",
    "read_json",
    "read_parquet",
    "read_pickle",
    "read_text",
    "system",
    "to_csv",
    "to_excel",
    "to_json",
    "to_parquet",
    "to_pickle",
    "urlopen",
    "urlretrieve",
    "write_bytes",
    "write_text",
})


class StaticCheckResult(BaseModel):
    """Result of validating generated model_code.py before Docker execution."""

    ok: bool
    errors: list[str] = Field(default_factory=list)


def _check_imports(tree: ast.AST) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    errors.append(
                        f"Line {node.lineno}: import '{alias.name}' is not in the allowlist."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                errors.append(f"Line {node.lineno}: relative imports are not allowed.")
                continue
            module = node.module or ""
            root = module.split(".", 1)[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                errors.append(
                    f"Line {node.lineno}: import from '{module}' is not in the allowlist."
                )
    return errors


def _check_forbidden_calls(tree: ast.AST) -> list[str]:
    errors: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALL_NAMES:
            errors.append(
                f"Line {node.lineno}: forbidden call '{node.func.id}()'."
            )
        elif isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTR_CALLS:
            errors.append(
                f"Line {node.lineno}: forbidden file/network/process call '.{node.func.attr}()'."
            )
    return errors


def _check_contract(tree: ast.AST) -> list[str]:
    for node in tree.body if isinstance(tree, ast.Module) else []:
        if isinstance(node, ast.FunctionDef) and node.name == "build_pipeline":
            total_args = len(node.args.posonlyargs) + len(node.args.args)
            if total_args >= 1:
                return []
            return ["Function 'build_pipeline' must accept at least one argument (seed)."]
    return ["Missing required top-level function: def build_pipeline(seed)."]


def check_generated_code(code: str) -> StaticCheckResult:
    """Validate syntax, import allowlist, forbidden calls, and build_pipeline(seed) contract."""
    if not code or not code.strip():
        return StaticCheckResult(ok=False, errors=["Generated code is empty."])

    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return StaticCheckResult(
            ok=False,
            errors=[f"SyntaxError at line {exc.lineno}: {exc.msg}"],
        )

    errors: list[str] = []
    errors.extend(_check_imports(tree))
    errors.extend(_check_forbidden_calls(tree))
    errors.extend(_check_contract(tree))
    return StaticCheckResult(ok=len(errors) == 0, errors=errors)
