"""Integrity checks for prepared TensorRT engines."""

import json

import pytest

from piper_runtime.artifacts import MANIFEST, inventory, is_prepared


@pytest.fixture
def prepared(tmp_path):
    """Make a complete two-partition cache without requiring a GPU."""
    folder = tmp_path / "target" / "voice"
    folder.mkdir(parents=True)
    for name in ("a.engine", "b.engine", "a.profile", "b.profile", "profiles.json"):
        (folder / name).write_bytes(b"original")
    (folder / MANIFEST).write_text(json.dumps(inventory(folder)), encoding="utf8")
    assert is_prepared(folder)
    return folder


@pytest.mark.parametrize("name", ["a.engine", "a.profile", "profiles.json", MANIFEST])
@pytest.mark.parametrize("change", ["missing", "empty", "modified"])
def test_reject_incomplete_or_stale_cache(prepared, name, change):
    file = prepared / name
    if change == "missing":
        file.unlink()
    else:
        file.write_bytes(b"" if change == "empty" else b"modified")
    assert not is_prepared(prepared)


def test_reject_extra_partition(prepared):
    (prepared / "c.engine").write_bytes(b"another")
    (prepared / "c.profile").write_bytes(b"another")
    assert not is_prepared(prepared)


def test_reject_wrong_target(prepared):
    other = prepared.parent.parent / "other" / prepared.name
    other.parent.mkdir()
    prepared.rename(other)
    assert not is_prepared(other)
