"""Check the completeness and identity of a prepared TensorRT cache."""

import hashlib
import json
from pathlib import Path

MANIFEST = "manifest.json"


def inventory(directory: Path) -> dict[str, object]:
    """Describe the whole engine set, including matching optimization profiles."""
    engines = sorted(directory.glob("*.engine"))
    profiles = sorted(directory.glob("*.profile"))
    if not engines or profiles != [p.with_suffix(".profile") for p in engines]:
        raise ValueError("Missing TensorRT engines or mismatched profile files")
    hashes = {}
    for path in [*engines, *profiles, directory / "profiles.json"]:
        if not path.stat().st_size:
            raise ValueError(f"Empty artifact: {path.name}")
        with path.open("rb") as stream:
            hashes[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema": 1,
        "target": directory.parent.name,
        "voice": directory.name,
        "files": hashes,
    }


def is_prepared(directory: Path) -> bool:
    """Reject old, corrupt, truncated or copied-in caches before ORT opens them."""
    try:
        expected = json.loads((directory / MANIFEST).read_text(encoding="utf8"))
        return inventory(directory) == expected
    except (OSError, ValueError):
        return False
