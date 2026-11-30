import os
import re
from functools import lru_cache
from typing import Optional
from urllib.parse import urlparse


def supabase_enabled() -> bool:
    return (os.getenv("SUPABASE_ENABLED") or "false").strip().lower() == "true"


def get_supabase_config_status() -> dict:
    url = (os.getenv("SUPABASE_URL") or "").strip()
    key = (os.getenv("SUPABASE_ANON_KEY") or "").strip()
    return {
        "enabled": supabase_enabled(),
        "configured": bool(url and key and is_valid_project_url(url)),
    }


def is_valid_project_url(url: str) -> bool:
    try:
        parsed = urlparse(url)
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and bool(re.fullmatch(r"[a-z0-9-]+\.supabase\.co", parsed.netloc))
        and parsed.path in {"", "/"}
        and not (parsed.params or parsed.query or parsed.fragment)
    )


@lru_cache(maxsize=1)
def get_supabase_client() -> Optional[object]:
    if not supabase_enabled():
        return None

    url = (os.getenv("SUPABASE_URL") or "").strip().rstrip("/")
    key = (os.getenv("SUPABASE_ANON_KEY") or "").strip()
    if not url or not key or not is_valid_project_url(url):
        return None

    try:
        from supabase import create_client
    except Exception:
        return None

    try:
        return create_client(url, key)
    except Exception:
        return None
