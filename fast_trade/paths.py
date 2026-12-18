"""User-owned storage shared by the CLI, MCP and research runners."""

import os
from pathlib import Path

from platformdirs import user_data_path


def archive_root() -> Path:
    """Respect an explicit archive, otherwise keep generated data outside the checkout."""
    override = os.environ.get("ARCHIVE_PATH")
    return Path(override).expanduser().absolute() if override else user_data_path("fast-trade", appauthor=False)


def resolve_path(value, base=None) -> Path:
    """Resolve archive:// paths and retain the caller's normal relative-path convention."""
    raw = os.fspath(value)
    if raw.startswith("archive://"):
        relative = Path(raw.removeprefix("archive://"))
        if relative.anchor or ".." in relative.parts:
            raise ValueError("Expected a relative path within the archive")
        return archive_root() / relative
    return (base or Path()) / Path(raw).expanduser()


def exchange_dirs(root):
    """Keep research artifacts out of candle discovery and archive updates."""
    reserved = {"research", "reports", "daily", "swing-demo", "portfolio", "screens", "screen_cache",
                "backtests", "benchmarks", "ml", "strategies"}
    return (name for name in os.listdir(root) if name not in reserved) if os.path.isdir(root) else ()
