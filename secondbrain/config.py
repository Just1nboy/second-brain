"""App configuration: paths, settings persistence, API key storage."""

import json
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
# SECONDBRAIN_DATA_DIR lets tests and the eval harness point the whole app
# (SQLite + Chroma + config) at a throwaway directory instead of data/.
DATA_DIR = Path(os.environ.get("SECONDBRAIN_DATA_DIR", APP_DIR / "data"))
UPLOADS_DIR = DATA_DIR / "uploads"
CHROMA_DIR = DATA_DIR / "chroma"
DB_PATH = DATA_DIR / "secondbrain.db"
CONFIG_PATH = DATA_DIR / "config.json"

KEYRING_SERVICE = "second-brain"
KEYRING_USER = "anthropic_api_key"

DEFAULTS = {
    "llm_provider": "anthropic",  # anthropic | ollama | none
    "anthropic_model": "claude-opus-4-8",
    "ollama_base_url": "http://localhost:11434",
    "ollama_model": "llama3.1",
    "chunk_size_chars": 1600,  # ~400 tokens at ~4 chars/token
    "chunk_overlap_chars": 200,
    "top_k": 6,
    "relevance_threshold": 0.25,
    "hybrid_search": True,  # fuse vector + BM25 keyword hits with RRF
    "query_rewrite": True,  # rewrite follow-up questions into standalone queries
    "watch_folders": [],
    "auto_scan_on_start": True,
}


def ensure_dirs() -> None:
    for d in (DATA_DIR, UPLOADS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    ensure_dirs()
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            pass
    return cfg


def save_config(cfg: dict) -> None:
    ensure_dirs()
    known = {k: cfg.get(k, v) for k, v in DEFAULTS.items()}
    CONFIG_PATH.write_text(json.dumps(known, indent=2), encoding="utf-8")


def get_api_key() -> str | None:
    """Anthropic API key: environment variable first, then the OS keychain."""
    env = os.environ.get("ANTHROPIC_API_KEY")
    if env:
        return env
    try:
        import keyring

        return keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
    except Exception:
        return None


def set_api_key(key: str) -> None:
    """Store (or clear) the API key in the OS keychain - never in a plaintext file."""
    import keyring

    if key:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key)
    else:
        try:
            keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
        except Exception:
            pass
