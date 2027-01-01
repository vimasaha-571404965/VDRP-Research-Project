"""Single LLM gateway for VDRP: caching, budget, 429 retry, validation, and logging.

Every LLM call in VDRP must go through this module (VDRP_BUILD_SPEC.md section 8.5).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from dotenv import load_dotenv
from openai import OpenAI, InternalServerError, RateLimitError
from pydantic import BaseModel, ValidationError

from vdrp.config import VdrpConfig, load_config
from vdrp.db import get_run_token_total, log_llm_call

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

PROVIDERS: dict[str, tuple[str, str, str]] = {
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
    ),
    "groq": (
        "https://api.groq.com/openai/v1",
        "GROQ_API_KEY",
        "GROQ_MODEL",
    ),
}

_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


class BudgetExceededError(RuntimeError):
    """Raised before making an API call that would exceed the token budget."""


class RateLimitExhaustedError(RuntimeError):
    """Raised when HTTP 429 retries are exhausted so a run can stop cleanly and resume."""


class InvalidLLMResponseError(RuntimeError):
    """Raised when LLM JSON output fails Pydantic validation even after one re-ask."""


class LLMResult(BaseModel):
    """Normalized result from one gateway call."""

    text: str
    provider: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cached: bool = False

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out


def _parse_bool_env(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _estimate_tokens(text: str) -> int:
    """Rough token estimate (4 chars ≈ 1 token) used for pre-call budget checks."""
    return max(1, len(text) // 4) if text else 0


def _strip_json_fences(text: str) -> str:
    """Remove optional ```json ... ``` markdown fences around JSON output."""
    stripped = text.strip()
    match = _FENCE_RE.match(stripped)
    if match:
        return match.group(1).strip()
    return stripped


def _extract_retry_after(exc: BaseException) -> float | None:
    """Read numeric Retry-After seconds from an OpenAI/HTTP 429 exception, if present."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None

    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None

    try:
        seconds = float(str(raw).strip())
    except ValueError:
        logger.warning("Ignoring non-numeric Retry-After header: %r", raw)
        return None

    return max(0.0, seconds)


def _make_provider_client(provider: str) -> tuple[OpenAI, str]:
    """Create an OpenAI-compatible client and read its model name from env."""
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Choose from: {sorted(PROVIDERS)}"
        )

    base_url, key_var, model_var = PROVIDERS[provider]
    api_key = os.getenv(key_var, "").strip()
    model = os.getenv(model_var, "").strip()

    if not api_key or not model:
        raise RuntimeError(
            f"Set {key_var} and {model_var} in .env before calling provider '{provider}'."
        )

    return OpenAI(base_url=base_url, api_key=api_key), model


def _default_fallback_provider(primary: str) -> str | None:
    if primary == "gemini":
        return "groq"
    if primary == "groq":
        return "gemini"
    return None


class LLMGateway:
    """Single gateway handling cache, token budget, 429 backoff, JSON validation, and logging."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        fallback_provider: str | None = None,
        fallback_model: str | None = None,
        fallback_client: Any | None = None,
        config: VdrpConfig | None = None,
        db_path: Path | str | None = None,
        run_id: str | None = None,
        experiment_mode: bool = False,
        allow_fallback: bool | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        load_dotenv()
        self.config = config or load_config()
        self.provider = (provider or os.getenv("LLM_PROVIDER", "gemini")).strip().lower()
        self.experiment_mode = experiment_mode
        self.db_path = Path(db_path) if db_path is not None else None
        self.run_id = run_id
        self.sleep_fn = sleep_fn
        self.cache_dir = Path(self.config.cache_dir)
        self.temperature = self.config.llm_temperature
        self.token_budget = self.config.token_budget_per_paper
        self.backoff_seconds = list(self.config.retry_backoff_seconds)

        if client is not None:
            self.client = client
            model_var = PROVIDERS.get(self.provider, ("", "", ""))[2]
            self.model = model or os.getenv(model_var, "fake-model")
        else:
            real_client, env_model = _make_provider_client(self.provider)
            self.client = real_client
            self.model = model or env_model

        # Experiment mode strictly disables provider fallback (spec section 8.5).
        if experiment_mode:
            self.allow_fallback = False
        elif allow_fallback is not None:
            self.allow_fallback = allow_fallback
        else:
            self.allow_fallback = _parse_bool_env("ALLOW_FALLBACK", default=False)

        self.fallback_provider = fallback_provider or _default_fallback_provider(self.provider)
        self.fallback_model = fallback_model
        self.fallback_client = fallback_client
        self._memory_tokens_used = 0

    @property
    def tokens_used(self) -> int:
        """Total uncached tokens consumed for this paper/run."""
        if self.db_path is not None and self.run_id is not None:
            return get_run_token_total(self.db_path, self.run_id, include_cached=False)
        return self._memory_tokens_used

    def _cache_path(
        self,
        provider: str,
        model: str,
        prompt: str,
        settings: dict[str, Any],
        repetition: int,
    ) -> Path:
        payload = json.dumps(
            [provider, model, prompt, settings, repetition],
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        if not path.exists():
            return None

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Ignoring unreadable cache file %s: %s", path, exc)
            return None

        if isinstance(data, dict) and "text" in data:
            return data
        return None

    def _write_cache(
        self,
        path: Path,
        text: str,
        tokens_in: int,
        tokens_out: int,
    ) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "text": text,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    def _log_call(self, stage: str, result: LLMResult, prompt: str) -> None:
        if self.db_path is not None and self.run_id is not None:
            log_llm_call(
                self.db_path,
                self.run_id,
                stage=stage,
                provider=result.provider,
                model=result.model,
                prompt=prompt,
                response=result.text,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                cached=result.cached,
            )

    def _call_with_retry(
        self,
        client: Any,
        model: str,
        prompt: str,
        temperature: float,
    ) -> tuple[str, int, int]:
        waits: list[float | None] = [*self.backoff_seconds, None]

        for attempt_idx, default_wait in enumerate(waits, start=1):
            try:
                reply = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                )

                text = reply.choices[0].message.content or ""
                usage = getattr(reply, "usage", None)
                tokens_in = int(getattr(usage, "prompt_tokens", 0) or 0)
                tokens_out = int(getattr(usage, "completion_tokens", 0) or 0)

                if tokens_in == 0 and tokens_out == 0:
                    total = int(getattr(usage, "total_tokens", 0) or 0)
                    tokens_in = total

                return text, tokens_in, tokens_out

            except (RateLimitError, InternalServerError) as exc:
                status_code = getattr(exc, "status_code", None)

                if status_code not in (429, 503):
                    raise

                if default_wait is None:
                    if status_code == 429:
                        raise RateLimitExhaustedError(
                            f"HTTP 429 exhausted after {attempt_idx} "
                            f"attempts for model '{model}'."
                        ) from exc

                    raise RuntimeError(
                        f"HTTP 503 exhausted after {attempt_idx} "
                        f"attempts for model '{model}'."
                    ) from exc

                retry_after = _extract_retry_after(exc)
                wait_s = retry_after if retry_after is not None else float(default_wait)

                logger.warning(
                    "HTTP %s from '%s'; retrying in %.1f seconds "
                    "(attempt %d/%d)",
                    status_code,
                    model,
                    wait_s,
                    attempt_idx,
                    len(waits) - 1,
                )
                self.sleep_fn(wait_s)

        raise RuntimeError(f"API retries exhausted for model '{model}'.")

    def _resolve_fallback(self) -> tuple[str, Any, str] | None:
        if not self.allow_fallback or not self.fallback_provider:
            return None

        if self.fallback_client is not None:
            model = self.fallback_model or "fallback-model"
            return self.fallback_provider, self.fallback_client, model

        try:
            client, model = _make_provider_client(self.fallback_provider)
        except RuntimeError as exc:
            logger.warning(
                "Fallback provider '%s' unavailable: %s",
                self.fallback_provider,
                exc,
            )
            return None

        return self.fallback_provider, client, self.fallback_model or model

    def ask(
        self,
        prompt: str,
        *,
        stage: str = "general",
        repetition: int = 0,
        settings: dict[str, Any] | None = None,
    ) -> LLMResult:
        """Send one prompt through the gateway with caching, budget enforcement, and retries."""
        effective_settings = {"temperature": self.temperature, **(settings or {})}
        temperature = float(effective_settings["temperature"])

        cache_path = self._cache_path(
            self.provider,
            self.model,
            prompt,
            effective_settings,
            repetition,
        )
        cached = self._read_cache(cache_path)

        if cached is not None:
            result = LLMResult(
                text=str(cached["text"]),
                provider=self.provider,
                model=self.model,
                tokens_in=int(cached.get("tokens_in", 0)),
                tokens_out=int(cached.get("tokens_out", 0)),
                cached=True,
            )
            self._log_call(stage, result, prompt)
            return result

        estimated_in = _estimate_tokens(prompt)
        if self.tokens_used + estimated_in > self.token_budget:
            raise BudgetExceededError(
                f"Token budget exceeded: used={self.tokens_used}, "
                f"estimated_next={estimated_in}, limit={self.token_budget}."
            )

        used_provider = self.provider
        used_model = self.model

        try:
            text, tokens_in, tokens_out = self._call_with_retry(
                self.client,
                self.model,
                prompt,
                temperature,
            )
        except RateLimitExhaustedError:
            fallback = self._resolve_fallback()
            if fallback is None:
                raise

            fb_provider, fb_client, fb_model = fallback
            logger.warning(
                "Falling back from '%s/%s' to '%s/%s' after HTTP 429 exhaustion.",
                self.provider,
                self.model,
                fb_provider,
                fb_model,
            )

            fb_cache = self._cache_path(
                fb_provider,
                fb_model,
                prompt,
                effective_settings,
                repetition,
            )
            fb_cached = self._read_cache(fb_cache)

            if fb_cached is not None:
                result = LLMResult(
                    text=str(fb_cached["text"]),
                    provider=fb_provider,
                    model=fb_model,
                    tokens_in=int(fb_cached.get("tokens_in", 0)),
                    tokens_out=int(fb_cached.get("tokens_out", 0)),
                    cached=True,
                )
                self._log_call(stage, result, prompt)
                return result

            used_provider, used_model = fb_provider, fb_model
            cache_path = fb_cache
            text, tokens_in, tokens_out = self._call_with_retry(
                fb_client,
                fb_model,
                prompt,
                temperature,
            )

        self._memory_tokens_used += tokens_in + tokens_out
        self._write_cache(cache_path, text, tokens_in, tokens_out)

        result = LLMResult(
            text=text,
            provider=used_provider,
            model=used_model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cached=False,
        )
        self._log_call(stage, result, prompt)
        return result

    def ask_json(
        self,
        prompt: str,
        schema: type[T],
        *,
        stage: str = "general",
        repetition: int = 0,
        settings: dict[str, Any] | None = None,
    ) -> tuple[T, LLMResult]:
        """Request JSON validated against a Pydantic schema, allowing one re-ask on failure."""
        first = self.ask(
            prompt,
            stage=stage,
            repetition=repetition,
            settings=settings,
        )

        try:
            parsed = schema.model_validate_json(_strip_json_fences(first.text))
            return parsed, first
        except (ValidationError, ValueError) as exc:
            logger.warning(
                "Invalid JSON from LLM in stage '%s'; re-asking once: %s",
                stage,
                exc,
            )
            reask_prompt = (
                f"{prompt}\n\n"
                "Your previous response did not match the required JSON schema.\n"
                f"Validation error: {exc}\n"
                "Return ONLY valid JSON matching the schema. Do not add markdown or commentary."
            )

            second = self.ask(
                reask_prompt,
                stage=f"{stage}_reask",
                repetition=repetition,
                settings=settings,
            )

            try:
                parsed = schema.model_validate_json(_strip_json_fences(second.text))
                return parsed, second
            except (ValidationError, ValueError) as exc2:
                raise InvalidLLMResponseError(
                    f"LLM output failed {schema.__name__} validation after 1 re-ask: {exc2}"
                ) from exc2
