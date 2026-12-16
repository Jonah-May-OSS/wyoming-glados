"""Prepare a voice and its TensorRT engines on the deployment GPU."""

import argparse
import json
import logging
import os
import tempfile
from pathlib import Path

from download import DEFAULT_URL, ensure_model_exists

from .artifacts import MANIFEST, inventory, is_prepared
from .runner import (
    PiperTTSRunner,
    engine_cache_dir,
    load_saved_profiles,
    unify_profile_cache,
)

_LOGGER = logging.getLogger(__name__)


def prepare(
    models_dir: Path,
    voice_name: str = "glados",
    *,
    local: bool = False,
    speaker: str | None = None,
) -> Path:
    """Fetch the voice and publish complete, verified engines for this target."""
    if (
        not voice_name
        or Path(voice_name).name != voice_name
        or voice_name in {".", ".."}
    ):
        raise ValueError("Expected a voice basename")
    if not local and not ensure_model_exists(models_dir, DEFAULT_URL, voice_name):
        raise RuntimeError(f"Cannot prepare voice {voice_name}")
    model = models_dir / f"{voice_name}.onnx"
    dest = engine_cache_dir(models_dir, model)
    if is_prepared(dest) and load_saved_profiles(dest):
        _LOGGER.info("Reusing %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".build-") as tmp:
        stage = Path(tmp) / "engines"
        runner = PiperTTSRunner(
            models_dir, voice_name, speaker=speaker, build_dir=stage
        )
        if (
            runner.session is None
            or "TensorrtExecutionProvider" not in runner.session.get_providers()
        ):
            raise RuntimeError("TensorRT unavailable during preparation")
        runner.warmup()
        unify_profile_cache(stage, strict=True)
        if not load_saved_profiles(stage):
            raise RuntimeError("Shape profile discovery failed")
        if engine_cache_dir(models_dir, model) != dest:
            raise RuntimeError("Voice or runtime changed during preparation")
        manifest = inventory(stage)
        manifest.update(target=dest.parent.name, voice=dest.name)
        (stage / MANIFEST).write_text(
            json.dumps(manifest, sort_keys=True), encoding="utf8"
        )
        previous = Path(tmp) / "previous"
        if dest.exists():
            dest.rename(previous)
        try:
            stage.rename(dest)
        except OSError:
            if previous.exists():
                previous.rename(dest)
            raise
    _LOGGER.info("Prepared %s", dest)
    return dest


def main() -> None:
    """Run the one-shot preparation command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=os.environ.get("MODELS_DIR", "/usr/src/models"),
    )
    parser.add_argument("--voice-name", default=os.environ.get("VOICE_NAME", "glados"))
    parser.add_argument("--speaker", default=os.environ.get("SPEAKER") or None)
    parser.add_argument(
        "--local",
        action="store_true",
        help="Use existing voice files without contacting the release server or replacing them",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    prepare(args.models_dir, args.voice_name, local=args.local, speaker=args.speaker)


if __name__ == "__main__":
    main()
