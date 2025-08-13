from typing import Dict, Any
import re


SENSITIVE_PATTERNS = [
    # Generic secrets
    re.compile(r"api[_-]?key\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]", re.IGNORECASE),
    re.compile(r"secret\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]", re.IGNORECASE),
    re.compile(r"token\s*[:=]\s*['\"][A-Za-z0-9_\-]{16,}['\"]", re.IGNORECASE),
    # AWS style keys (basic heuristic)
    re.compile(r"AKIA[0-9A-Z]{16}"),
    # Password lines
    re.compile(r"password\s*[:=]\s*.+", re.IGNORECASE),
]


def redact_sensitive(text: str) -> str:
    """
    Redact obvious secrets from text. Heuristic only.
    """
    if not text:
        return text
    redacted = text
    for pattern in SENSITIVE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def enforce_client_mode_policies(payload: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply client-mode security policies to API payloads before persisting/returning.
    Currently: redact sensitive content fields.
    """
    secured = dict(payload)
    for key in ("raw_prompt", "original_text", "processed_text", "description", "title"):
        if key in secured and isinstance(secured[key], str):
            secured[key] = redact_sensitive(secured[key])
    return secured


