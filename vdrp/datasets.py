"""Host-side real dataset resolver (VDRP_BUILD_SPEC.md section 6, Stage 6).

Non-Negotiable Rule 1 / Rule 4:
- Never generate or substitute synthetic data.
- If the real dataset cannot be obtained, return available=False so Rule R3 gives NOT_ASSESSABLE.
"""

from __future__ import annotations

import logging
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

import pandas as pd
from pydantic import BaseModel, Field
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, load_wine

logger = logging.getLogger(__name__)

MAX_DOWNLOAD_BYTES = 50 * 1024 * 1024  # 50 MB safety cap for MVP

_BUILTIN_LOADERS: dict[str, Callable[[], object]] = {
    "iris": load_iris,
    "wine": load_wine,
    "breast_cancer": load_breast_cancer,
    "digits": load_digits,
}

_ALIASES: dict[str, str] = {
    "fisher iris": "iris",
    "iris dataset": "iris",
    "uci iris": "iris",
    "wine dataset": "wine",
    "uci wine": "wine",
    "breast cancer": "breast_cancer",
    "breast cancer wisconsin": "breast_cancer",
    "wisconsin breast cancer": "breast_cancer",
    "wdbc": "breast_cancer",
    "digits dataset": "digits",
    "optical digits": "digits",
}


class DatasetInfo(BaseModel):
    """Metadata returned after resolving (or failing to resolve) a real dataset."""

    available: bool
    is_synthetic: bool = False
    source: str = ""
    path: str | None = None
    target: str | None = None
    n_rows: int = 0
    n_classes: int = 0
    columns: dict[str, str] = Field(default_factory=dict)
    schema_text: str = ""
    error: str | None = None


def _normalize_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", " ", name.strip().lower()).strip()
    if cleaned in _ALIASES:
        return _ALIASES[cleaned]
    underscored = cleaned.replace(" ", "_")
    if underscored in _BUILTIN_LOADERS:
        return underscored
    return underscored


def _inspect_csv(csv_path: Path, target: str, source: str) -> DatasetInfo:
    try:
        frame = pd.read_csv(csv_path)
    except Exception as exc:
        logger.warning("Failed to read CSV %s: %s", csv_path, exc)
        return DatasetInfo(
            available=False,
            is_synthetic=False,
            source=source,
            path=str(csv_path),
            target=target,
            error=f"Could not read dataset CSV '{csv_path}': {exc}",
        )

    if frame.empty:
        return DatasetInfo(
            available=False,
            is_synthetic=False,
            source=source,
            path=str(csv_path),
            target=target,
            error=f"Dataset CSV '{csv_path}' is empty.",
        )

    if target not in frame.columns:
        return DatasetInfo(
            available=False,
            is_synthetic=False,
            source=source,
            path=str(csv_path),
            target=target,
            error=(
                f"Target column '{target}' not found in dataset columns: "
                f"{list(frame.columns)}"
            ),
        )

    columns = {str(col): str(dtype) for col, dtype in frame.dtypes.items()}
    lines = [
        f"rows: {len(frame)}",
        f"target: {target} ({columns[target]}, {int(frame[target].nunique(dropna=True))} classes)",
        "features:",
        *[f"  - {col}: {dtype}" for col, dtype in columns.items() if col != target],
    ]
    return DatasetInfo(
        available=True,
        is_synthetic=False,
        source=source,
        path=str(csv_path),
        target=target,
        n_rows=len(frame),
        n_classes=int(frame[target].nunique(dropna=True)),
        columns=columns,
        schema_text="\n".join(lines),
    )


def _download_csv(url: str, dest_path: Path) -> None:
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError(f"Unsupported dataset URL scheme: {url}")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "VDRP-DatasetResolver/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read(MAX_DOWNLOAD_BYTES + 1)
    if len(data) > MAX_DOWNLOAD_BYTES:
        raise ValueError(f"Dataset exceeds {MAX_DOWNLOAD_BYTES} byte MVP safety cap.")
    dest_path.write_bytes(data)


def resolve_dataset(
    dataset_name: str,
    target: str,
    *,
    dataset_link: str | None = None,
    local_path: Path | str | None = None,
    dest_dir: Path | str = "runs/datasets",
) -> DatasetInfo:
    """Resolve a real classification dataset to a local CSV on the host.

    Order: explicit local_path -> built-in real sklearn dataset -> direct CSV URL.
    Never fabricates synthetic data.
    """
    out_dir = Path(dest_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Explicit user-supplied local CSV
    if local_path is not None:
        p = Path(local_path)
        if not p.exists():
            return DatasetInfo(
                available=False,
                source="local_file",
                target=target,
                error=f"Provided dataset file not found: {p}",
            )
        return _inspect_csv(p, target, source=f"local:{p.name}")

    # 2. Built-in real benchmark datasets from scikit-learn
    norm = _normalize_name(dataset_name)
    if norm in _BUILTIN_LOADERS:
        loader = _BUILTIN_LOADERS[norm]
        bunch = loader(as_frame=True)
        frame = bunch.frame.copy()
        if target != "target" and "target" in frame.columns and target not in frame.columns:
            frame = frame.rename(columns={"target": target})
        csv_path = out_dir / f"{norm}.csv"
        frame.to_csv(csv_path, index=False)
        return _inspect_csv(csv_path, target, source=f"sklearn:{norm}")

    # 3. Direct public CSV URL
    if dataset_link and dataset_link.strip().lower().startswith(("http://", "https://")):
        url = dataset_link.strip()
        slug = re.sub(r"[^a-z0-9_]+", "_", norm or "dataset")
        csv_path = out_dir / f"{slug}.csv"
        try:
            _download_csv(url, csv_path)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            logger.warning("Dataset download failed from %s: %s", url, exc)
            return DatasetInfo(
                available=False,
                source=url,
                target=target,
                error=f"Could not download dataset from '{url}': {exc}",
            )
        return _inspect_csv(csv_path, target, source=url)

    # 4. Unavailable — never fall back to synthetic data
    return DatasetInfo(
        available=False,
        is_synthetic=False,
        target=target,
        error=(
            f"Real dataset '{dataset_name}' is unavailable automatically. "
            "Provide a local CSV file or a direct public CSV URL (no synthetic fallback)."
        ),
    )
