from __future__ import annotations

import hashlib
from pathlib import Path


def test_data_checksum_is_documented() -> None:
    root = Path(__file__).resolve().parents[1]
    config = (root / "configs/base.yaml").read_text(encoding="utf-8")
    expected = "50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229"
    assert expected in config
    archive = root / "data/downloads/ml-100k.zip"
    if archive.exists():
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == expected
