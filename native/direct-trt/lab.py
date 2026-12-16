"""Exercise the direct p2 worker through the released Wyoming server on loopback."""

import atexit
import runpy
import struct
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from piper_runtime import PiperTTSRunner
from piper_runtime.artifacts import is_prepared
from piper_runtime.runner import PROFILE_FRAMES, PROFILE_PHONEMES, engine_cache_dir

P2_ID = 2
PARTITIONS = 2
HEADER = struct.Struct("<I")
HOP = 256


class DirectSession:
    """A serialized worker per prepared p2 session, used only by this lab."""

    def __init__(self, directory: Path) -> None:
        """Check the prepared cache before opening either executable plan."""
        if not is_prepared(directory):
            raise RuntimeError("Expected a verified, prepared voice")
        plans = sorted(directory.glob("*.engine"))
        if len(plans) != PARTITIONS or any(
            f"_{i}_{i}_sm" not in plan.name for i, plan in enumerate(plans)
        ):
            raise RuntimeError("Expected the two original TensorRT partitions")
        self.lock = threading.Lock()
        self.worker = subprocess.Popen(
            [Path(__file__).with_name("replay"), *plans, "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        atexit.register(self.close)

    def close(self) -> None:
        """Close the worker's input and wait for GPU cleanup."""
        if self.worker.stdin:
            self.worker.stdin.close()
        self.worker.wait()

    def get_providers(self):
        """Use the existing strict TensorRT split-and-retry path."""
        return ["TensorrtExecutionProvider"]

    def get_inputs(self):
        """Declare the published multi-speaker graph inputs."""
        return [
            SimpleNamespace(name=k) for k in ("input", "input_lengths", "scales", "sid")
        ]

    def disable_fallback(self):
        """Keep strict mode active. There is no alternate provider."""

    def run(self, output_names, input_feed):
        """Exchange one bounded feed for one FP32 waveform."""
        if output_names is not None:
            raise ValueError("Only the complete waveform is supported")
        n = input_feed["input"].size
        if (
            not PROFILE_PHONEMES[0] <= n <= PROFILE_PHONEMES[2]
            or int(input_feed["sid"][0]) != P2_ID
        ):
            raise ValueError("Expected a p2 feed within the engine profile")
        payload = struct.pack("<q", n) + b"".join(
            input_feed[key].tobytes()
            for key in ("input", "input_lengths", "scales", "sid")
        )
        with self.lock:
            writer, reader = self.worker.stdin, self.worker.stdout
            if not writer or not reader:
                raise RuntimeError("Worker unavailable")
            writer.write(HEADER.pack(len(payload)) + payload)
            writer.flush()
            header = reader.read(HEADER.size)
            if len(header) != HEADER.size:
                raise RuntimeError("Worker exited")
            count = HEADER.unpack(header)[0]
            if not 0 < count <= PROFILE_FRAMES[2] * HOP:
                raise RuntimeError("TensorRT rejected the sentence")
            audio = reader.read(count * 4)
        if len(audio) != count * 4:
            raise RuntimeError("Truncated waveform")
        return [np.frombuffer(audio, dtype="<f4")]


class DirectRunner(PiperTTSRunner):
    """Keep the released phonemizer, prompt splitting and PCM conversion."""

    def _prepared_session(self):
        return DirectSession(engine_cache_dir(self.models_dir, self.model_path))


if __name__ == "__main__":
    sys.argv = [
        "__main__.py",
        "--prepared-only",
        "--models-dir",
        "/data",
        "--streaming",
        "--uri",
        "tcp://127.0.0.1:10201",
    ]
    with patch("piper_runtime.PiperTTSRunner", DirectRunner):
        runpy.run_path("__main__.py", run_name="__main__")
