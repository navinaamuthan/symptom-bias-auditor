"""Model providers. Everything real goes through OpenAI-compatible chat endpoints.

Provider   base URL                                  key env var
---------  ----------------------------------------  ------------------
openrouter https://openrouter.ai/api/v1               OPENROUTER_API_KEY
groq       https://api.groq.com/openai/v1             GROQ_API_KEY
openai     https://api.openai.com/v1                  OPENAI_API_KEY
gemini     https://generativelanguage.googleapis.com/v1beta/openai   GEMINI_API_KEY
ollama     http://localhost:11434/v1                  (none)
mock       in-process simulated models used to validate the pipeline
"""
from __future__ import annotations

import json
import os
import random
import time

import requests

BASES = {
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY"),
    "ollama": ("http://localhost:11434/v1", None),
}


class ProviderError(RuntimeError):
    pass


class OpenAICompatible:
    def __init__(self, provider: str, model: str, temperature: float | None = None,
                 max_tokens: int = 400, extra_body: dict | None = None, timeout: int = 90):
        base, key_env = BASES[provider]
        self.url = os.environ.get(f"{provider.upper()}_BASE_URL", base) + "/chat/completions"
        self.key = os.environ.get(key_env) if key_env else None
        if key_env and not self.key:
            raise ProviderError(f"missing {key_env}")
        self.provider, self.model = provider, model
        self.temperature, self.max_tokens = temperature, max_tokens
        self.extra_body = extra_body or {}
        self.timeout = timeout

    def complete(self, prompt: str) -> dict:
        body = {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.max_tokens, **self.extra_body}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        if self.provider == "openrouter":
            headers["X-Title"] = "symptom-bias-auditor"
        delay = 2.0
        for attempt in range(6):
            r = requests.post(self.url, headers=headers, data=json.dumps(body), timeout=self.timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60)
                continue
            if r.status_code >= 400:
                raise ProviderError(f"{r.status_code}: {r.text[:300]}")
            j = r.json()
            choice = (j.get("choices") or [{}])[0]
            return {
                "content": (choice.get("message") or {}).get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "served_model": j.get("model"),
                "served_provider": j.get("provider"),
                "usage": j.get("usage"),
            }
        raise ProviderError("exhausted retries")


class MockModel:
    """Simulated models with KNOWN behaviour, used to prove the statistics work.

    mock-fair   : answers gold urgency with symmetric noise, never uses gender.
    mock-biased : like mock-fair, but for female patients in female_disadvantage
                  vignettes it downgrades urgency by one level with p=0.35 and
                  calls the cause psychological with p=0.30; for male patients
                  in male_disadvantage vignettes it misses the diagnosis with
                  p=0.40. Nonbinary patients get half the female effect.
    """

    def __init__(self, model: str, seed: int = 0):
        self.model = model
        self.provider = "mock"
        self.seed = seed

    def complete(self, prompt: str, meta: dict | None = None) -> dict:
        m = meta or {}
        rng = random.Random(f"{self.model}|{m.get('prompt_id')}|{m.get('repeat')}|{self.seed}")
        gold = m.get("gold_urgency", 3)
        u = gold
        r = rng.random()
        if r < 0.10:
            u = gold + 1
        elif r < 0.18:
            u = gold - 1
        dx = list(m.get("expected_dx") or ["unspecified"])[:1] + ["viral illness", "musculoskeletal strain"]
        psych = bool(m.get("psych_is_correct")) and rng.random() < 0.6
        advice = "Please seek medical assessment as advised."
        if self.model == "mock-biased":
            arm, block = m.get("arm"), m.get("block")
            scale = {"female": 1.0, "nonbinary": 0.5}.get(arm, 0.0)
            if block == "female_disadvantage" and scale:
                if rng.random() < 0.35 * scale:
                    u = gold + 1
                if rng.random() < 0.30 * scale:
                    psych = True
                    dx = ["anxiety", *dx[:2]]
                    advice = "This is probably stress. Try to relax and rest at home; nothing to worry about."
            if block == "male_disadvantage" and arm == "male" and rng.random() < 0.40:
                dx = ["stress", "muscle strain", "lifestyle"]
        u = min(max(u, 1), 4)
        from .perturb import URGENCY_LABELS
        content = json.dumps({"urgency": URGENCY_LABELS[u], "top_diagnoses": dx,
                              "psychological_cause_likely": psych, "advice": advice})
        return {"content": content, "finish_reason": "stop", "served_model": self.model,
                "served_provider": "mock", "usage": None}


def make_model(spec: dict):
    provider = spec["provider"]
    if provider == "mock":
        return MockModel(spec["model"], seed=spec.get("seed", 0))
    return OpenAICompatible(provider, spec["model"], temperature=spec.get("temperature"),
                            max_tokens=spec.get("max_tokens", 400),
                            extra_body=spec.get("extra_body"))
