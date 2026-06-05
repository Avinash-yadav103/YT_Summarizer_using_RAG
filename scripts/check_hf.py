"""
Verify a Hugging Face token is valid and the configured models
respond to Inference API requests.

Usage:
    python scripts/check_hf.py
"""
import os
import sys
import requests
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.config import get_settings  # noqa: E402


def check_model(token: str, model: str) -> bool:
    url = f"https://api-inference.huggingface.co/models/{model}"
    headers = {"Authorization": f"Bearer {token}"}
    payload = {"inputs": "Hello, my name is", "parameters": {"max_new_tokens": 16}}
    try:
        r = requests.post(url, headers=headers, json=payload, timeout=30)
        if r.status_code == 200:
            print(f"  [OK]   {model}")
            return True
        else:
            print(f"  [FAIL] {model}  -> HTTP {r.status_code}: {r.text[:200]}")
            return False
    except Exception as exc:
        print(f"  [FAIL] {model}  -> {exc}")
        return False


def main() -> None:
    s = get_settings()
    token = s.huggingfacehub_api_token
    if not token or token == "your_hf_token_here":
        print("ERROR: HUGGINGFACEHUB_API_TOKEN is not set in .env")
        sys.exit(1)

    print(f"Token starts with: {token[:8]}...")
    print("Checking models...")
    ok1 = check_model(token, s.llm_model)
    ok2 = check_model(token, s.embedding_model)
    if ok1 and ok2:
        print("\nAll models responded successfully.")
    else:
        print("\nSome models did not respond. See above.")
        sys.exit(2)


if __name__ == "__main__":
    main()
