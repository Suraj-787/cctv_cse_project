"""
AI verification of saved alert frames.

Supports two providers, chosen with VERIFIER_PROVIDER in .env:
  - "openrouter" (default when OPENROUTER_API_KEY is set): free vision models via OpenRouter
  - "gemini": Google Gemini API (requires a project with free tier or billing)

verify_event() returns either {"text": <model reply>, "provider": ..., "model": ...}
or {"error": {"code": ..., "status": ..., "message": ...}}.
"""

import os
import re
import json
import base64
import time
import requests
from dotenv import load_dotenv

# Load .env from the project root regardless of the current working directory
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(_PROJECT_ROOT, ".env"))

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

PROVIDER = os.getenv("VERIFIER_PROVIDER", "openrouter" if OPENROUTER_API_KEY else "gemini").lower()

# gemini-2.5-flash is no longer available to new API keys; override via GEMINI_MODEL in .env
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Free OpenRouter vision models, tried in order. Free models are often rate-limited
# upstream, so falling through to the next one keeps verification working.
# Override with a comma-separated OPENROUTER_MODELS in .env.
OPENROUTER_MODELS = [
    m.strip() for m in os.getenv(
        "OPENROUTER_MODELS",
        "nvidia/nemotron-3.5-super-vl:free,"
        "google/gemma-4-31b-it:free,"
        "google/gemma-4-26b-a4b-it:free,"
        "openrouter/free",
    ).split(",") if m.strip()
]

# Cap on frames sent per request (evenly sampled) so long videos don't hit payload limits
MAX_IMAGES = int(os.getenv("VERIFIER_MAX_IMAGES", "8"))

REQUEST_TIMEOUT = 180


def provider_label():
    """Human-readable name of the active provider, for log output."""
    return "OpenRouter" if PROVIDER == "openrouter" else "Gemini"


def _build_prompt(violation_type):
    """Create specific prompts based on violation type."""
    if violation_type and violation_type.lower() == "fight":
        return """
You are verifying a classroom violation related to PHYSICAL AGGRESSION/FIGHTING ONLY.

Your task: Determine if students are engaged in a physical fight or aggressive physical contact.

What counts as a fight:
- Physical aggression between students
- Grappling, pushing, hitting, or wrestling
- Violent physical contact

What does NOT count:
- Normal gestures or movements
- Students talking or sitting
- Any non-aggressive behavior

Return ONLY JSON:
{
  "violation": "fight | none",
  "confidence": 0-1,
  "reason": "short description"
}
"""
    if violation_type and violation_type.lower() == "phone":
        return """
You are verifying a classroom violation related to MOBILE PHONE USAGE ONLY.

Your task: Determine if a student is using a mobile phone.

What counts as phone usage:
- Student holding a phone to their ear
- Student looking at/using a phone screen
- Visible phone in student's hand being used

What does NOT count:
- Hand near face without visible phone
- Normal gestures like covering face, scratching, or resting head
- Any other classroom activity

Return ONLY JSON:
{
  "violation": "phone | none",
  "confidence": 0-1,
  "reason": "short description"
}
"""
    # Generic prompt for both violations (backward compatibility)
    return """
You are verifying a classroom violation.

Allowed violations:
1. Student fight (physical aggression)
2. Student using a mobile phone

Ignore normal gestures.
If unsure, respond with "none".

Return ONLY JSON:
{
  "violation": "fight | phone | none",
  "confidence": 0-1,
  "reason": "short"
}
"""


def _sample(image_paths, limit):
    """Pick at most `limit` paths, evenly spread across the list (keeps first and last)."""
    if limit <= 0 or len(image_paths) <= limit:
        return list(image_paths)
    if limit == 1:
        return [image_paths[0]]
    step = (len(image_paths) - 1) / (limit - 1)
    return [image_paths[round(i * step)] for i in range(limit)]


def _encode(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def _error(code, status, message):
    return {"error": {"code": code, "status": status, "message": message}}


def _verify_gemini(prompt_text, images_b64):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")

    parts = [{"text": prompt_text}]
    parts += [{"inlineData": {"mimeType": "image/jpeg", "data": b}} for b in images_b64]

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"
    # Send the key as a header so it never appears in URLs or error logs
    response = requests.post(url, json={"contents": [{"parts": parts}]},
                             headers={"x-goog-api-key": GEMINI_API_KEY}, timeout=REQUEST_TIMEOUT)
    data = response.json()

    if "candidates" in data:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        return {"text": text, "provider": "gemini", "model": GEMINI_MODEL}
    if "error" in data:
        return data
    return _error(response.status_code, "UNEXPECTED_RESPONSE", str(data)[:500])


def _verify_openrouter(prompt_text, images_b64):
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set in .env")

    content = [{"type": "text", "text": prompt_text}]
    content += [{"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b}"}}
                for b in images_b64]
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}

    failures = []
    for model in OPENROUTER_MODELS:
        # One retry per model for transient upstream rate limits, then move on
        for attempt in range(2):
            try:
                response = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    json={"model": model, "messages": [{"role": "user", "content": content}]},
                    headers=headers, timeout=REQUEST_TIMEOUT,
                )
                data = response.json()
            except (requests.RequestException, ValueError) as e:
                failures.append(f"{model}: {e}")
                break

            if "choices" in data and data["choices"]:
                text = data["choices"][0].get("message", {}).get("content") or ""
                if text.strip():
                    return {"text": text, "provider": "openrouter",
                            "model": data.get("model", model)}
                failures.append(f"{model}: empty response")
                break

            err = data.get("error", {})
            code = err.get("code", response.status_code)
            failures.append(f"{model}: {code} {err.get('message', str(data)[:200])}")
            if code == 429 and attempt == 0:
                time.sleep(3)
                continue
            if code in (401, 402):
                # Bad key or no credits: other models won't help
                return _error(code, "AUTH_OR_CREDITS", err.get("message", "OpenRouter rejected the request"))
            break

    return _error(503, "ALL_MODELS_FAILED", "No OpenRouter model succeeded. " + " | ".join(failures))


def parse_verdict(text):
    """
    Extract {"violation", "confidence", "reason"} from a model reply.

    Tries strict JSON first, then falls back to field-by-field extraction because
    free models sometimes return slightly malformed JSON (e.g. an unquoted string).
    Returns None if no violation field can be found.
    """
    if not text:
        return None

    start, end = text.find("{"), text.rfind("}") + 1
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start:end])
            if isinstance(data, dict) and "violation" in data:
                data["violation"] = str(data["violation"])
                data["confidence"] = float(data.get("confidence") or 0)
                return data
        except (json.JSONDecodeError, TypeError, ValueError):
            pass

    violation = re.search(r'"?violation"?\s*:\s*"?([A-Za-z_]+)', text)
    if not violation:
        return None
    confidence = re.search(r'"?confidence"?\s*:\s*"?([0-9]*\.?[0-9]+)', text)
    reason = re.search(r'"?reason"?\s*:\s*"?(.*?)"?\s*(?:,\s*"\w+"\s*:|\}|$)', text, re.S)
    return {
        "violation": violation.group(1),
        "confidence": float(confidence.group(1)) if confidence else 0.0,
        "reason": reason.group(1).strip() if reason else "N/A",
    }


def verify_event(image_paths, violation_type=None):
    """
    Verify classroom violations in images.

    Args:
        image_paths: List of image file paths to verify
        violation_type: Specific violation to check for ("fight" or "phone").
                       If None, checks for both.
    """
    prompt_text = _build_prompt(violation_type)
    images_b64 = [_encode(p) for p in _sample(image_paths, MAX_IMAGES)]

    if PROVIDER == "openrouter":
        result = _verify_openrouter(prompt_text, images_b64)
    elif PROVIDER == "gemini":
        result = _verify_gemini(prompt_text, images_b64)
    else:
        raise RuntimeError(f"Unknown VERIFIER_PROVIDER '{PROVIDER}' (use 'openrouter' or 'gemini')")
    result["frames_sent"] = len(images_b64)
    return result
