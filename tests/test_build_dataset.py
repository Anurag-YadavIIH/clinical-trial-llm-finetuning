"""The dataset is not in the repository, so a fresh clone must get a clear message."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    cmd = [sys.executable, str(ROOT / "scripts" / "build_dataset.py"), *map(str, args)]
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


def test_missing_archive_or_folder_is_explained(tmp_path):
    archive, root = tmp_path / "corpus.tar.gz", tmp_path / "corpus"
    no_archive = run("--archive", archive, "--root", root)
    archive.write_bytes(b"")
    not_unpacked = run("--archive", archive, "--root", root)

    for result, missing in ((no_archive, archive), (not_unpacked, root)):
        assert result.returncode == 1
        assert f"STOP: {missing} not found" in result.stderr
        assert "docs/data.md" in result.stderr
        assert "Traceback" not in result.stderr
