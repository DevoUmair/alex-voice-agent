"""Quick Anthropic / Claude connectivity check.

Run from the project root (no space in the path):
    uv run python scripts/check_anthropic.py
"""

import os
import sys
from dotenv import load_dotenv

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
load_dotenv(os.path.join(ROOT, ".env"))

from src.config.settings import settings


def mask_key(key: str) -> str:
    if len(key) < 12:
        return "***"
    return f"{key[:10]}...{key[-4:]}"


def main() -> int:
    print("=== Anthropic / Claude connectivity test ===")

    api_key = settings.ANTHROPIC_API_KEY.strip()
    model = settings.ANTHROPIC_MODEL

    if not api_key:
        print("FAIL: ANTHROPIC_API_KEY is missing in .env")
        return 1

    if "invalid" in api_key.lower():
        print("FAIL: ANTHROPIC_API_KEY looks like a placeholder")
        return 1

    print(f"API key: {mask_key(api_key)}")
    print(f"Model:   {model}")
    print("Sending a short test prompt...")

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model,
            max_tokens=64,
            messages=[
                {
                    "role": "user",
                    "content": "Reply with exactly: Claude is working",
                }
            ],
        )
        text = "".join(
            block.text for block in response.content if getattr(block, "type", "") == "text"
        ).strip()
        print(f"Reply:   {text}")
        print(f"Usage:   input={response.usage.input_tokens} output={response.usage.output_tokens}")
        print("SUCCESS: Anthropic is working")
        return 0
    except Exception as e:
        print(f"FAIL: {type(e).__name__}: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
