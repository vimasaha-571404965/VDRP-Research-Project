"""Configuration loader backed by config.yaml and Pydantic validation."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path("config.yaml")


class VdrpConfig(BaseModel):
    """Validated runtime settings and ablation switches."""

    model_config = ConfigDict(extra="forbid")

    # Ablation switches
    evidence_check: bool = True
    completeness_gate: bool = True
    repair_attempts: int = Field(default=2, ge=0, le=5)
    audit_enabled: bool = True
    section_selection: bool = True
    repair_on_mismatch: bool = False  # True ONLY for E4 ablation

    # Extraction and token budget
    extraction_token_cap: int = Field(default=12_000, gt=0)
    token_budget_per_paper: int = Field(default=30_000, gt=0)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    retry_backoff_seconds: list[int] = Field(default_factory=lambda: [5, 15, 45])

    # Evaluation defaults
    tolerance_pp: float = Field(default=2.0, gt=0.0)
    report_tolerances_pp: list[float] = Field(default_factory=lambda: [1.0, 2.0, 5.0])
    default_seeds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    default_test_size: float = Field(default=0.2, gt=0.0, lt=1.0)

    # Docker sandbox limits
    sandbox_image: str = "vdrp-sandbox"
    sandbox_timeout_s: int = Field(default=300, gt=0)
    sandbox_cpus: str = "2"
    sandbox_memory: str = "2g"
    sandbox_pids_limit: int = Field(default=256, gt=0)

    # Local storage paths
    db_path: str = "runs/vdrp.db"
    runs_dir: str = "runs"
    cache_dir: str = "runs/llm_cache"


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> VdrpConfig:
    """Load and validate config.yaml into a VdrpConfig instance."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        logger.error("Config file not found: %s", cfg_path)
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    raw_text = cfg_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    if data is None:
        return VdrpConfig()
    if not isinstance(data, dict):
        logger.error("Config file must contain a YAML mapping: %s", cfg_path)
        raise ValueError(f"Config file must contain a YAML mapping: {cfg_path}")

    return VdrpConfig.model_validate(data)
