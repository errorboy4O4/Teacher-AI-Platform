"""Diagnose the LLM configuration before running the pipeline.

Supports OpenAI-compatible providers such as:
  - RoutLLM: https://routllm.pro/v1
  - OpenAI:  https://api.openai.com/v1
  - OpenRouter / Groq / Gemini OpenAI-compat endpoints

Run from the project root:
    python scripts/check_llm.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env", override=False)

from app.config import settings, startup_warnings  # noqa: E402

OK, BAD, WARN, INFO = "  [ok]", "  [FAIL]", "  [warn]", "  [..]"


def header(text: str) -> None:
    print(f"\n{text}\n{'-' * len(text)}")


def mask(value: str) -> str:
    if not value:
        return "(empty)"
    if len(value) <= 8:
        return "***"
    return f"{value[:6]}...{value[-4:]}"


def main() -> int:
    header("1. Environment")
    env = ROOT / ".env"
    if not env.exists():
        print(f"{BAD} no .env file at {env}")
        print("       Copy .env.example to .env and add your RoutLLM key.")
        return 1

    print(f"{OK} .env found at {env}")
    if not settings.has_api_key:
        print(f"{BAD} LLM_API_KEY is empty")
        return 1

    print(f"{OK} LLM_API_KEY loaded ({mask(settings.api_key)})")
    print(f"{INFO} base URL   = {settings.base_url}")
    print(f"{INFO} model      = {settings.model}")
    print(f"{INFO} strong     = {settings.strong_model or '(same model)'}")
    print(f"{INFO} embeddings = {settings.embedding_backend}")

    for warning in startup_warnings():
        print(f"{WARN} {warning}")

    base = settings.base_url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {settings.api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/teacher-ai-platform",
        "X-Title": "Teacher AI Platform",
    }

    header("2. Reachable models")
    models: list[str] = []
    try:
        response = httpx.get(f"{base}/models", headers=headers, timeout=30)
        if response.status_code == 401:
            print(f"{BAD} 401 Unauthorized - key is wrong for this endpoint")
            print(f"       Response: {response.text[:300]}")
            return 1
        if response.status_code >= 400:
            print(f"{WARN} model listing failed: HTTP {response.status_code}")
            print(f"       Response: {response.text[:300]}")
        else:
            models = sorted(
                item.get("id", "")
                for item in response.json().get("data", [])
                if item.get("id")
            )
            print(f"{OK} {len(models)} models visible")
            for model in models[:40]:
                print(f"       {model}")
            if settings.model and models and settings.model not in models:
                print(f"{WARN} configured model {settings.model!r} is not in the list")
                candidates = [m for m in models if "gemini" in m.lower()]
                if candidates:
                    print(f"       Gemini candidates: {', '.join(candidates[:8])}")
    except Exception as exc:  # noqa: BLE001
        print(f"{WARN} model listing failed: {exc}")
        print("       Continuing with the configured model.")

    header("3. Chat completion")
    payload = {
        "model": settings.model,
        "messages": [
            {"role": "system", "content": "You are a terse assistant."},
            {"role": "user", "content": "Reply with exactly: OK"},
        ],
        "temperature": 0,
        "max_tokens": 40,
    }
    try:
        response = httpx.post(
            f"{base}/chat/completions",
            headers=headers,
            json=payload,
            timeout=settings.request_timeout,
        )
        if response.status_code != 200:
            print(f"{BAD} HTTP {response.status_code}: {response.text[:700]}")
            if response.status_code == 502:
                print("       Upstream provider failed. Wait and retry, or switch model.")
            if response.status_code == 402:
                print("       Insufficient credits on the provider account.")
            if response.status_code == 429:
                print("       Rate limited. Wait and retry with LLM_MAX_CONCURRENCY=1.")
            return 1
        text = response.json()["choices"][0]["message"]["content"]
        print(f"{OK} {settings.model}: {text[:160]!r}")
    except Exception as exc:  # noqa: BLE001
        print(f"{BAD} chat request failed: {exc}")
        return 1

    header("4. JSON mode")
    payload_json = {
        "model": settings.model,
        "messages": [
            {
                "role": "user",
                "content": 'Return exactly {"ok": true, "provider": "routllm"} and nothing else.',
            }
        ],
        "temperature": 0,
        "max_tokens": 80,
        "response_format": {"type": "json_object"},
    }
    try:
        response = httpx.post(
            f"{base}/chat/completions",
            headers=headers,
            json=payload_json,
            timeout=settings.request_timeout,
        )
        if response.status_code != 200:
            print(f"{WARN} JSON mode rejected: HTTP {response.status_code}")
            print(f"       {response.text[:300]}")
            print("       The app can still work via structured repair.")
        else:
            text = response.json()["choices"][0]["message"]["content"]
            try:
                parsed = json.loads(text)
                print(f"{OK} JSON mode works: {parsed}")
            except json.JSONDecodeError:
                print(f"{WARN} response is not pure JSON: {text[:200]!r}")
                print("       structured.py will attempt repair.")
    except Exception as exc:  # noqa: BLE001
        print(f"{WARN} JSON mode test failed: {exc}")

    header("Result")
    print("Chat generation is working. Run the pipeline:\n")
    print("    python -m streamlit run ui/streamlit_app.py")
    print("    python -m app.cli tests/fixtures/stem_life_processes.txt --period-length 40")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
