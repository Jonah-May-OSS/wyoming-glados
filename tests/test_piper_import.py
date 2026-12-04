"""Which piper-tts package the phonemizer comes from.

piper-tts 1.9 renamed ``piper`` to ``piper_tts`` and kept ``piper`` as a
warning alias until 2.0. piper-tts is not installed in the test environment, so
stand-in modules play both layouts.
"""

import sys
import types

import pytest

from piper_runtime.runner import _espeak_phonemizer_class


class NewName:
    """Stand-in for piper_tts.phonemize_espeak.EspeakPhonemizer."""


class OldName:
    """Stand-in for piper.phonemize_espeak.EspeakPhonemizer."""


def _install(monkeypatch: pytest.MonkeyPatch, package: str, phonemizer: type) -> None:
    module = types.ModuleType(f"{package}.phonemize_espeak")
    module.EspeakPhonemizer = phonemizer  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    monkeypatch.setitem(sys.modules, module.__name__, module)


def _hide(monkeypatch: pytest.MonkeyPatch, package: str) -> None:
    # None in sys.modules makes the import raise ModuleNotFoundError.
    monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.setitem(sys.modules, f"{package}.phonemize_espeak", None)


def test_new_package_name_is_preferred(monkeypatch: pytest.MonkeyPatch) -> None:
    _install(monkeypatch, "piper_tts", NewName)
    _install(monkeypatch, "piper", OldName)
    assert _espeak_phonemizer_class() is NewName


def test_old_package_name_still_works(monkeypatch: pytest.MonkeyPatch) -> None:
    """piper-tts 1.8 and earlier ship only ``piper``."""
    _hide(monkeypatch, "piper_tts")
    _install(monkeypatch, "piper", OldName)
    assert _espeak_phonemizer_class() is OldName


def test_neither_installed_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _hide(monkeypatch, "piper_tts")
    _hide(monkeypatch, "piper")
    with pytest.raises(ModuleNotFoundError):
        _espeak_phonemizer_class()


def test_a_broken_new_package_is_not_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing dependency inside piper_tts must surface, not fall back."""
    _install(monkeypatch, "piper", OldName)
    package = types.ModuleType("piper_tts")
    package.__path__ = []  # a package, so the submodule lookup reaches finders
    monkeypatch.setitem(sys.modules, "piper_tts", package)
    monkeypatch.delitem(sys.modules, "piper_tts.phonemize_espeak", raising=False)

    class _Finder:
        @staticmethod
        def find_spec(name: str, *_args: object) -> None:
            if name == "piper_tts.phonemize_espeak":
                raise ModuleNotFoundError(
                    "No module named 'espeakbridge'", name="espeakbridge"
                )

    monkeypatch.setattr(sys, "meta_path", [_Finder(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as err:
        _espeak_phonemizer_class()
    assert err.value.name == "espeakbridge"
