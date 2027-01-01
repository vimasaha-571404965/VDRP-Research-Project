from __future__ import annotations
import json
import time
from typing import Any, Dict, Optional, Tuple

# Token ledger: tracks LLM usage per session
token_ledger: Dict[str, int] = {"total": 0, "per_stage": {}}


class FakeLLMClient:
    """A fake LLM client for unit testing that costs no tokens."""

    def __init__(self):
        self.responses: list[dict] = []
        self.call_count = 0

    def _call(self, prompt: str, **kwargs) -> Tuple[str, int]:
        """Simulate an LLM call. Returns (response_text, token_count)."""
        self.call_count += 1
        # Store a fake response for audit purposes
        response = {
            "call_id": self.call_count,
            "timestamp": time.time(),
            "status": "ok",
        }
        self.responses.append(response)
        return json.dumps(response), 0  # 0 tokens for fake client

    def chat(self, messages: list[dict], **kwargs) -> Tuple[str, int]:
        """Chat-style LLM call for testing."""
        return self._call(json.dumps(messages))

    def complete(self, prompt: str, **kwargs) -> Tuple[str, int]:
        """Completion-style LLM call for testing."""
        return self._call(prompt)

    def __call__(self, prompt: str, **kwargs) -> Tuple[str, int]:
        """Allow direct call syntax."""
        return self._call(prompt)


class RealLLMClient:
    """Real LLM client that goes through vdrp/llm/client.py."""

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key
        # In production, this would be an Anthropic client
        # self.client = Anthropic(api_key=api_key)

    def chat(self, messages: list[dict], **kwargs) -> Tuple[str, int]:
        """Make a real LLM call."""
        # response = self.client.messages.create(...)
        # For now, simulate
        return json.dumps({"status": "unavailable"}), 0

    def complete(self, prompt: str, **kwargs) -> Tuple[str, int]:
        """Make a real completion call."""
        return json.dumps({"status": "unavailable"}), 0


def get_client(fake: bool = True) -> FakeLLMClient | RealLLMClient:
    """Get the appropriate LLM client instance."""
    if fake:
        return FakeLLMClient()
    return RealLLMClient()


def log_tokens(stage: str, count: int) -> None:
    """Log token usage for a stage."""
    token_ledger["total"] += count
    token_ledger["per_stage"][stage] = token_ledger["per_stage"].get(stage, 0) + count


def get_token_usage() -> dict:
    """Get current token usage summary."""
    return {"total": token_ledger["total"], "per_stage": dict(token_ledger["per_stage"])}