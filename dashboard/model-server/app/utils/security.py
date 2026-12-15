"""
Security utilities: server-to-server API authentication, secret redaction,
and safe path validation.
"""

import hmac
import re
from pathlib import Path
from typing import Optional
from fastapi import Header, HTTPException, status


_BEARER_RE = re.compile(r"^Bearer\s+(.+)$", re.IGNORECASE)
_SECRET_PATTERNS = [
    re.compile(r"hf_[A-Za-z0-9]{10,}"),
    re.compile(r"(?i)(x-api-key|authorization|hf_token|api_key)\s*[:=]\s*[^\s,;]+"),
]


def redact_secrets(message: str, known_secrets: Optional[list] = None) -> str:
    """Redact known secrets and token patterns from log or error strings."""
    if not message:
        return message
    sanitized = str(message)
    if known_secrets:
        for secret in known_secrets:
            if secret and len(secret) >= 4:
                sanitized = sanitized.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED]", sanitized)
    return sanitized


def ensure_within_directory(base_dir: Path, target_path: Path) -> Path:
    """Resolve target_path and guarantee it stays within base_dir (prevents path traversal)."""
    resolved_base = base_dir.resolve()
    resolved_target = target_path.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError as exc:
        raise ValueError(f"Access denied: path escapes approved directory ({resolved_base.name}).") from exc
    return resolved_target


def verify_api_key(
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None, alias="Authorization"),
) -> None:
    """
    Verifies internal server-to-server authentication.
    - If MODEL_SERVER_API_KEY is configured, a matching X-API-Key or Bearer token is required.
    - In production, MODEL_SERVER_API_KEY is guaranteed to be set (enforced by Settings).
    - In development/test without a configured key, local unauthenticated access is permitted.
    """
    from app.dependencies import get_container
    settings = get_container().settings
    configured_key = (settings.model_server_api_key or "").strip()
    if not configured_key:
        if settings.is_production:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Server authentication is misconfigured.",
            )
        return

    provided_key = (x_api_key or "").strip()
    if not provided_key and authorization:
        match = _BEARER_RE.match(authorization.strip())
        if match:
            provided_key = match.group(1).strip()

    if not provided_key or not hmac.compare_digest(provided_key, configured_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing model server API key.",
        )
