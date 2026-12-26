import base64
import hashlib
import hmac
import json
import time
from typing import Optional

from fastapi import Header, HTTPException

from . import config


def create_token(username: str, ttl_seconds: int = 86400) -> str:
    """Create an HMAC-SHA256 signed bearer token."""
    payload = json.dumps({"sub": username, "exp": int(time.time()) + ttl_seconds}, separators=(",", ":")).encode()
    b64 = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    sig = hmac.new(config.AUTH_SECRET.encode(), b64.encode(), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def verify_token(token: str) -> Optional[str]:
    """Validate token signature and expiration; return username or None."""
    try:
        b64, sig = token.split(".", 1)
        expected = hmac.new(config.AUTH_SECRET.encode(), b64.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, expected):
            return None
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded).decode())
        if data.get("exp", 0) < time.time():
            return None
        return str(data.get("sub"))
    except Exception:
        return None


def authenticate_user(username: str, password: str) -> bool:
    return hmac.compare_digest(username, config.ADMIN_USER) and hmac.compare_digest(password, config.ADMIN_PASS)


def require_client_auth(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> str:
    """
    Allow either:
    1) Dashboard Bearer token (Authorization: Bearer <token>)
    2) External application API Key (X-API-Key: <SPECTRALAI_API_KEY>)
    """
    if x_api_key and hmac.compare_digest(x_api_key, config.SPECTRALAI_API_KEY):
        return "api-key-client"
    if authorization and authorization.lower().startswith("bearer "):
        user = verify_token(authorization.split(" ", 1)[1].strip())
        if user:
            return user
    raise HTTPException(
        status_code=401,
        detail="Unauthorized: sign in to obtain a Bearer token or supply a valid X-API-Key header.",
    )
