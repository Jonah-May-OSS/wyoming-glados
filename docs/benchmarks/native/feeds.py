"""Export the p2 ORT feeds and measure the Python process after replay."""

import ctypes
import gc
from pathlib import Path

import numpy as np

from piper_runtime import runner

r = runner.PiperTTSRunner(Path("/data"), prepared_only=True)
if r.session is None:
    raise RuntimeError("Expected a prepared session")
d = runner.engine_cache_dir(r.models_dir, r.model_path)
opts = runner.build_providers(
    d, timing_cache_dir=d.parent, profiles=runner.load_saved_profiles(d)
)[0][1]
Path("/tmp/opts").write_text(
    "".join(f"{k} {int(v) if isinstance(v, bool) else v}\n" for k, v in opts.items()),
    encoding="utf8",
)
session = r.session
orig = session.run
rows = []


class Recorder:
    """Capture the Python runner's feeds without changing ORT methods."""

    def run(self, output_names, input_feed):
        """Record one sentence before inference."""
        rows.append(input_feed)
        return orig(output_names, input_feed)

    def get_providers(self):
        """Expose the original provider list."""
        return session.get_providers()


r.session = Recorder()
try:
    for text in [
        "Yes.",
        "The living room lights are on.",
        "The temperature is 72 degrees and the humidity is 45 percent.",
        "Your timer has finished. Please check the oven before you leave.",
    ]:
        list(r.run_tts_stream(text))
finally:
    r.session = session
EXPECTED_SENTENCES = 5
if len(rows) != EXPECTED_SENTENCES:
    raise RuntimeError("Expected five p2 feeds")
with Path("/tmp/inputs").open("wb") as f:
    for row in rows:
        np.array([row["input"].size], dtype="int64").tofile(f)
        for k in ["input", "input_lengths", "scales", "sid"]:
            row[k].tofile(f)
for _ in range(35):
    for row in rows:
        samples = orig(None, row)[0]
        if not np.any(samples):
            raise RuntimeError("Silent output")
del samples
gc.collect()
ctypes.CDLL(None).malloc_trim(0)
print(
    [
        line
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmHWM", "VmRSS"))
    ]
)
