"""The single door to the LLM: reads the key, caches, retries, counts tokens."""
import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

PROVIDERS = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai/",
    "groq": "https://api.groq.com/openai/v1",
}
TOKEN_LIMIT = 30_000
CACHE = Path("runs/llm_cache")


class Gateway:
    def __init__(self, provider: str = "gemini", client=None):
        self.provider = provider
        self.model = os.getenv(f"{provider.upper()}_MODEL")
        key = os.getenv(f"{provider.upper()}_API_KEY")
        if client is None and not (key and self.model):
            raise RuntimeError(f"Set {provider.upper()}_API_KEY and _MODEL in .env")
        self.client = client or OpenAI(api_key=key, base_url=PROVIDERS[provider])
        self.tokens_used = 0  # one Gateway object per paper

    def ask(self, prompt: str, repetition: int = 0) -> str:
        key = json.dumps([self.provider, self.model, prompt, repetition])
        cached = CACHE / f"{hashlib.sha256(key.encode()).hexdigest()}.txt"
        if cached.exists():
            return cached.read_text(encoding="utf-8")

        # Rough pre-check (4 characters is about 1 token)
        if self.tokens_used + len(prompt) // 4 > TOKEN_LIMIT:
            raise RuntimeError("Token budget for this paper would be exceeded")

        for wait in (5, 15, 45, None):
            try:
                reply = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}])
                break
            except RateLimitError:
                if wait is None:
                    raise
                time.sleep(wait)

        self.tokens_used += reply.usage.total_tokens
        text = reply.choices[0].message.content
        CACHE.mkdir(parents=True, exist_ok=True)
        cached.write_text(text, encoding="utf-8")
        return text


if __name__ == "__main__":
    gateway = Gateway()
    print(gateway.ask("Reply with the single word: ready", repetition=int(time.time())))
    print("Tokens used:", gateway.tokens_used)
