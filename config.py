"""
Central configuration module for the Gemini-Connected SQL Insight Agent (MCP).

Loads settings from environment variables / `.env` safely without ever exposing
API keys or database passwords in logs or string representations.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

# Load `.env` once if it exists (does not overwrite already-set OS env vars)
load_dotenv(ENV_FILE, override=False)


def _parse_int(name: str, default: int, min_value: int, max_value: int) -> int:
    """Safely parse a bounded integer from an environment variable."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(min_value, min(max_value, value))


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from `.env`."""

    # Google Gemini API settings
    gemini_api_key: str = field(repr=False)
    gemini_model: str

    # MySQL read-only database settings
    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str = field(repr=False)

    # Query execution safety limits
    max_query_rows: int
    query_timeout_seconds: int

    def has_gemini_key(self) -> bool:
        """Return True if a non-placeholder Google Gemini API key is configured."""
        key = self.gemini_api_key.strip()
        return bool(key) and key != "your_gemini_api_key_here"

    def has_db_credentials(self) -> bool:
        """Return True if MySQL username and non-placeholder password are set."""
        pwd = self.db_password.strip()
        return bool(self.db_user.strip()) and bool(pwd) and pwd != "replace_with_strong_readonly_password"

    def safe_summary(self) -> dict[str, object]:
        """Return a log-safe dictionary of settings with all secrets masked."""
        return {
            "gemini_model": self.gemini_model,
            "gemini_api_key": "configured" if self.has_gemini_key() else "missing",
            "db_host": self.db_host,
            "db_port": self.db_port,
            "db_name": self.db_name,
            "db_user": self.db_user,
            "db_password": "***" if self.db_password else "missing",
            "max_query_rows": self.max_query_rows,
            "query_timeout_seconds": self.query_timeout_seconds,
        }


def get_settings(reload_env: bool = False) -> Settings:
    """Build a `Settings` instance from the current environment."""
    if reload_env and ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=True)

    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        db_host=os.getenv("DB_HOST", "127.0.0.1").strip(),
        db_port=_parse_int("DB_PORT", default=3306, min_value=1, max_value=65535),
        db_name=os.getenv("DB_NAME", "sql_insight_db").strip(),
        db_user=os.getenv("DB_USER", "sql_insight_ro").strip(),
        db_password=os.getenv("DB_PASSWORD", "").strip(),
        max_query_rows=_parse_int("MAX_QUERY_ROWS", default=200, min_value=1, max_value=1000),
        query_timeout_seconds=_parse_int("QUERY_TIMEOUT_SECONDS", default=15, min_value=1, max_value=120),
    )


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """
    Configure application logging to `stderr`.

    Writing logs strictly to `stderr` (never `stdout`) ensures our stdio MCP
    server never corrupts JSON-RPC protocol messages on `stdout`.
    """
    logger = logging.getLogger("sql_insight_agent")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    logger.setLevel(level)
    return logger
