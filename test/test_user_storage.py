import json
from pathlib import Path

import pytest

from fast_trade import mcp_server, paths
from fast_trade.archive import db_helpers
from fast_trade.cli import app
from fast_trade.research.config import load
from scripts.prepare_swing_data import main


def test_user_storage_from_empty_checkout(tmp_path, monkeypatch, cli_runner):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    monkeypatch.chdir(checkout)
    monkeypatch.delenv("ARCHIVE_PATH", raising=False)
    archive = tmp_path / "user" / "fast-trade"
    monkeypatch.setattr(paths, "user_data_path", lambda name, appauthor: archive)
    assert cli_runner.invoke(app, ["archive-path"]).stdout.strip() == str(archive)
    assert mcp_server.archive_path() == str(archive)
    main(["--demo"])
    example = Path(__file__).resolve().parents[1] / "swing_example.yml"
    assert load(example)["assets"]["BTC"] == str(archive / "swing-demo/BTC.parquet")
    result = cli_runner.invoke(app, ["research", "run", str(example)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["id"] == 1
    assert (archive / "research/runs.sqlite3").is_file()
    assert list((archive / "research").glob("*.parquet"))
    assert not list(checkout.iterdir())


def test_override_and_nonmarket_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("ARCHIVE_PATH", str(tmp_path))
    monkeypatch.setattr(db_helpers, "ARCHIVE_PATH", str(tmp_path))
    assert paths.resolve_path("archive://screens/file.json") == tmp_path / "screens/file.json"
    assert paths.resolve_path("local.parquet", tmp_path) == tmp_path / "local.parquet"
    with pytest.raises(ValueError, match="relative path"):
        paths.resolve_path("archive://../outside")
    for folder in ("research", "daily", "swing-demo", "coinbase"):
        directory = tmp_path / folder
        directory.mkdir()
        (directory / "BTC.parquet").touch()
    assert db_helpers.get_local_assets() == [("coinbase", "BTC")]
