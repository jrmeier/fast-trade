"""Verify session isolation across collection, real writes, and child processes."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize("preset_archive", [False, True])
def test_session_archive_isolation(tmp_path, preset_archive):
    suite = tmp_path / "suite"
    suite.mkdir()
    shutil.copyfile(Path(__file__).with_name("conftest.py"), suite / "conftest.py")
    sentinel = tmp_path / "ft_archive" / "coinbase" / "BTC-USD.parquet"
    sentinel.parent.mkdir(parents=True)
    sentinel.write_bytes(b"external archive must remain untouched")
    before = hashlib.sha256(sentinel.read_bytes()).hexdigest()
    (suite / "test_probe.py").write_text(textwrap.dedent('''
        import os
        from pathlib import Path
        import subprocess
        import sys
        from fast_trade.archive import db_helpers

        # Collection-time imports must already see the isolated archive.
        ARCHIVE = Path(os.environ["ARCHIVE_PATH"])
        assert ARCHIVE.name.startswith("fast-trade-pytest-archive-")
        assert Path(db_helpers.ARCHIVE_PATH) == ARCHIVE

        def test_mock_download_writes_in_inherited_archive():
            subprocess.run([sys.executable, "mock_download.py"], check=True)
            assert (ARCHIVE / "coinbase" / "BTC-USD.parquet").is_file()

        def test_explicit_fixture_override(archive_env):
            assert Path(os.environ["ARCHIVE_PATH"]) == archive_env
            assert archive_env != ARCHIVE
    '''))
    (tmp_path / "mock_download.py").write_text('''
import datetime
from pathlib import Path
from unittest.mock import patch
import polars as pl
from fast_trade.archive import update_kline
frame = pl.DataFrame({"date": [datetime.datetime(2024, 1, 1)],
                      "open": [100.0], "high": [100.0], "low": [100.0],
                      "close": [100.0], "volume": [1.0]})
with patch.object(update_kline, "get_product_candles", return_value=(frame, {})), \\
     patch.object(update_kline.time, "sleep"):
    path = update_kline.update_kline("BTC-USD", "coinbase")
assert Path(path).is_file()
''')
    env = os.environ.copy()
    if preset_archive:
        env["ARCHIVE_PATH"] = str(sentinel.parents[1])
    else:
        env.pop("ARCHIVE_PATH", None)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    wrapper = textwrap.dedent('''
        import os
        import pytest
        before = os.environ.get("ARCHIVE_PATH")
        result = pytest.main(["-q", "suite", "-o", "addopts="])
        assert os.environ.get("ARCHIVE_PATH") == before
        raise SystemExit(result)
    ''')
    result = subprocess.run(
        [sys.executable, "-c", wrapper], cwd=tmp_path, env=env,
        capture_output=True, text=True, timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert hashlib.sha256(sentinel.read_bytes()).hexdigest() == before
    assert list(sentinel.parents[1].rglob("*.*")) == [sentinel]
