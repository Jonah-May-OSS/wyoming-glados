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


def test_local_voice_never_downloaded(tmp_path, monkeypatch):
    from piper_runtime import build

    def reject_download(*_args):
        pytest.fail("local mode contacted the download helper")

    monkeypatch.setattr(build, "ensure_model_exists", reject_download)
    monkeypatch.setattr(build, "engine_cache_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(build, "is_prepared", lambda _folder: True)
    monkeypatch.setattr(
        build, "load_saved_profiles", lambda _folder: {"profile": "test"}
    )
    assert build.prepare(tmp_path, local=True) == tmp_path


def test_strict_profile_rewrite_propagates_partial_failure(tmp_path, monkeypatch):
    from pathlib import Path

    from flatbuffers import flexbuffers

    from piper_runtime.runner import unify_profile_cache

    for i in range(2):
        (tmp_path / f"graph_{i}_{i}_sm86.profile").write_bytes(
            flexbuffers.Dumps({str(i): [1, 2, 3, 4]})
        )
    replace = Path.replace

    def fail_second(self, dest):
        if dest.name.startswith("graph_1"):
            raise OSError("disk full")
        return replace(self, dest)

    monkeypatch.setattr(Path, "replace", fail_second)
    with pytest.raises(OSError, match="disk full"):
        unify_profile_cache(tmp_path, strict=True)


def test_builder_uses_serving_environment(tmp_path, monkeypatch):
    """The initContainer must warm the selected voice and speaker."""
    import sys
    from unittest.mock import Mock

    from piper_runtime import build

    prepare = Mock()
    monkeypatch.setattr(build, "prepare", prepare)
    monkeypatch.setattr(sys, "argv", ["build", "--local"])
    monkeypatch.setenv("MODELS_DIR", str(tmp_path))
    monkeypatch.setenv("VOICE_NAME", "custom")
    monkeypatch.setenv("SPEAKER", "potato")
    build.main()
    prepare.assert_called_once_with(tmp_path, "custom", local=True, speaker="potato")
