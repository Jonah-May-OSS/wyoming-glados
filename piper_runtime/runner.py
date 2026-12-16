"""Run the GLaDOS Piper VITS voice through ONNX Runtime.

This replaces the two-stage ForwardTacotron + HiFiGAN path and its
torch_tensorrt compilation. A single-stage VITS graph removes the TorchScript
wrapper, the engine-probe subprocess, and the manual mel windowing that the old
vocoder profile required.

Provider settings come from measurements on an RTX 4080 (see
`dataset_tools/README.md`):

* **FP32, not FP16.** FP32 was faster (7.5 vs 8.5 ms median) *and* avoids the
  layernorm overflow TensorRT warns about on this graph.
* **Explicit shape profiles, discovered at load.** This note used to say the
  opposite - that the internal tensors at partition boundaries "cannot be
  enumerated by hand" and that inferred profiles "do not cause per-inference
  engine rebuilds". Both were wrong, and being wrong confidently is why it went
  unexamined: inferred profiles rebuild on nearly every request, because the
  stochastic duration predictor hands the decoder a new length each time.
  Measured 2939 ms per utterance against 9.9 ms with profiles set. They cannot
  be enumerated by hand, but ONNX Runtime will name them on request - see
  `_trt_profiles`.
* **Engine cache on disk, keyed per model; timing cache shared.** With a warm
  timing cache a build is ~10s, against ~39s on a machine that has never built
  this graph. Engines are GPU-architecture specific and must be built on the
  deployment device. See `engine_cache_dir` for why the key is the model's
  content hash rather than a single shared directory, and `build_providers` for
  why the timing cache deliberately sits outside it.
* **`scales` stays a runtime input.** `scales[1]` is `length_scale`, which
  feeds the output-length computation, so TensorRT classifies `scales` as a
  shape tensor - and shape tensors must be Int32/Int64, not float. It logs
  "scales is a shape tensor but its data type is not allowed" and runs that one
  subgraph on CUDA. Freezing the scales as a constant silences that, but then
  TensorRT cannot build the engine at all (a Myelin convolution-bias assert)
  and the whole graph drops to CUDA, so the partial fallback is the cheaper
  failure. `dataset_tools/export_glados.sh` documents this under BAKE_SCALES.

Measured against the legacy ForwardTacotron + HiFiGAN path on the same GPU and
sentences: median 8 ms vs 49 ms per utterance, 209x vs 36-51x realtime,
536 MiB vs 1098 MiB of VRAM, and ~2s vs 41s to a serving-ready process.
Against the other providers on the same graph: CPU 85 ms, CUDA 140 ms. The
CUDA provider is slower than CPU here because it cannot take enough of the
graph to avoid constant host/device copies.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import importlib.metadata
import json
import logging
import re
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .artifacts import is_prepared
from .normalize import normalize_text

_LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 22050
SAMPLE_WIDTH = 2
CHANNELS = 1

# Piper's phoneme sequence markers (piper.const).
PAD = "_"
BOS = "^"
EOS = "$"

# Warmed with a real vowel, in preference order, so predicted durations -
# and therefore the decoder's input length - resemble live traffic. Falls
# back to the pad phoneme if a voice's map somehow has none of these.
WARMUP_PHONEMES = ("ɑ", "a", "ə", "ɪ", "i", "oʊ", "ˈoʊ")

# TensorRT builder effort, 0-5. ORT's default is 3, which spends minutes
# searching kernel tactics for a graph this size. Level 2 keeps most of the
# inference speed for a fraction of the build time, and since every millisecond
# saved at build time is paid back only once per voice while cold-start delay
# is felt on every deploy, the trade favours building fast.
BUILDER_OPTIMIZATION_LEVEL = 2
TRT_FP16 = False

# VITS inference scales: [noise_scale, length_scale, noise_w].
DEFAULT_NOISE_SCALE = 0.667
DEFAULT_NOISE_W = 0.8
DEFAULT_LENGTH_SCALE = 1.0
DEFAULT_ESPEAK_VOICE = "en-us"

_INT16_MAX = 32767.0


class Session(Protocol):
    """The slice of an onnxruntime InferenceSession this module uses.

    The `...` bodies below look redundant next to the docstrings, and GitHub
    code quality reports them as dead ("statement has no effect"). They are
    not. An ellipsis body is what marks a method as a stub; a docstring-only
    body is a real body that falls off the end returning None, so removing
    them makes the type checker fail both methods for not returning a value
    on all code paths. Verified by deleting them: the error count doubled.

    The return types are Sequence, not list, because that is what
    onnxruntime.InferenceSession actually declares - `run` returns a Sequence
    of arrays and `get_providers` a Sequence[str]. Narrowing either to list
    makes the real session fail to satisfy this protocol, which only shows up
    where onnxruntime is installed: locally it is absent, so the import is
    unresolved and pyright never compares the two. Both call sites are
    Sequence-safe (indexing one result, logging the other).
    """

    def run(
        self, output_names: list[str] | None, input_feed: dict[str, Any]
    ) -> Sequence[Any]:
        """Execute the model."""
        ...

    def get_providers(self) -> Sequence[str]:
        """Return the execution providers actually in use."""
        ...


# TensorRT optimization-profile bounds.
#
# Without explicit profiles ONNX Runtime compiles an engine for whatever shape
# it first sees, then RECOMPILES whenever a later shape falls outside it. VITS
# samples its decoder length from the stochastic duration predictor, so that
# length differs on every request even for identical input - measured at 2939
# ms per utterance, essentially a rebuild each time, against 9.9 ms once
# profiles are set.
#
# Phoneme bucketing plus repeated warmup passes were an expensive way of
# widening that profile by brute force. Declaring the range up front does it in
# one build.
PROFILE_PHONEMES = (8, 128, 512)  # min, opt, max
# Decoder frames (hop 256 at 22050 Hz): 2048 ~= 23.8s of audio. TensorRT sizes
# its activation memory to the max, so this cap is the main VRAM lever: 4096
# held ~1630 MiB, 2048 holds ~1165 MiB with identical latency. A 512-id piece
# at the pinned length_scale 1.15 decodes to ~1250 frames, so the cap is only
# crossed at alpha >~1.65; _synthesize_piece splits such pieces and retries.
PROFILE_FRAMES = (8, 512, 2048)
# How many times _synthesize_piece may halve a piece TensorRT rejects.
_MAX_RESPLIT_DEPTH = 2
# Each round discovers one subgraph's inputs; the graph has two TRT
# subgraphs today, so this is headroom rather than a tuning knob.
_PROFILE_DISCOVERY_ROUNDS = 6

_MISSING_PROFILE_MARKER = (
    "Following input(s) has no associated shape profiles provided:"
)


def missing_profile_inputs(message: str) -> list[str]:
    """Tensor names ONNX Runtime says still need a shape profile.

    The graph is partitioned - the `scales` shape-tensor rejection splits it -
    so the TensorRT subgraphs' inputs are internal tensors like
    `/Range_output_0`, not the model's named inputs. Rather than hard-code
    names that change on every re-export, ask ONNX Runtime: a deliberately
    incomplete profile makes it fail immediately, listing exactly what it
    wants, without building anything.
    """
    if _MISSING_PROFILE_MARKER not in message:
        return []
    # Only the marker's own line. ONNX Runtime errors are multi-line - the
    # caller logs splitlines()[0] for exactly that reason - so reading to the
    # end of the message appends the following sentence to the last tensor
    # name. strip() does not remove it, so that name matches nothing, the
    # profile comes back empty, and the session falls back to rebuilding an
    # engine per request.
    # splitlines() on an empty tail is [], so index 0 would raise. Inside
    # _trt_profiles that IndexError is swallowed by the outer handler and
    # silently abandons every profile - the failure this parsing serves.
    tail_lines = message.split(_MISSING_PROFILE_MARKER, 1)[1].splitlines()
    tail = tail_lines[0] if tail_lines else ""
    return [name.strip() for name in tail.split(",") if name.strip()]


def tensor_dims(model_path: Path) -> dict[str, list[Any]]:
    """Return every tensor's declared dimensions, symbolic names included."""
    # Local: onnx is only needed for TensorRT profile discovery, so a
    # CPU-only server never pays to import it.
    import onnx

    model = onnx.load(str(model_path), load_external_data=False)
    dims: dict[str, list[Any]] = {}
    for info in list(model.graph.value_info) + list(model.graph.input):
        shape = info.type.tensor_type.shape
        dims[info.name] = [
            d.dim_value if d.HasField("dim_value") else (d.dim_param or "")
            for d in shape.dim
        ]
    return dims


def profile_for(
    names: Sequence[str],
    dims_by_name: dict[str, list[Any]],
    phonemes: int,
    frames: int,
) -> str:
    """One `name:dxdxd,...` profile string for the given bound.

    Symbolic dimensions are resolved by meaning, not position: anything
    mentioning `phonemes` scales with the input length (`batch_size*phonemes`
    included, since batch is 1), `batch_size` is 1, and any remaining symbol is
    the data-dependent decoder length - which is the whole reason this exists.
    Returns "" if a name has no declared shape, so the caller can fall back
    rather than emit a profile that is quietly wrong.
    """
    parts: list[str] = []
    for name in names:
        dims = dims_by_name.get(name)
        if dims is None:
            return ""
        resolved: list[int] = []
        for dim in dims:
            if isinstance(dim, int) and dim > 0:
                resolved.append(dim)
            elif "phonemes" in str(dim):
                resolved.append(phonemes)
            elif str(dim) == "batch_size":
                resolved.append(1)
            else:
                resolved.append(frames)
        parts.append(f"{name}:{'x'.join(str(d) for d in resolved)}")
    return ",".join(parts)


def build_providers(
    cache_dir: Path | None,
    *,
    use_trt: bool = True,
    timing_cache_dir: Path | None = None,
    builder_optimization_level: int = BUILDER_OPTIMIZATION_LEVEL,
    profiles: dict[str, str] | None = None,
) -> list[Any]:
    """Build the ONNX Runtime provider chain, TensorRT first when enabled.

    The chain degrades gracefully: if the TensorRT provider cannot load, or a
    subgraph is unsupported, ONNX Runtime falls back per-subgraph to CUDA and
    then CPU instead of aborting the process - unlike the torch_tensorrt path,
    where a stale engine could segfault the interpreter on deserialization.

    `timing_cache_dir` should be SHARED across models while `cache_dir` is
    per-model. The timing cache records how fast each candidate kernel ran on
    this GPU, which is a property of the hardware, not of the weights - so a
    new voice can reuse it and skip re-timing every kernel it has already
    measured. Nesting it inside the per-model directory throws that away on
    every retrain, which is most of what makes a cold build slow.
    """
    providers: list[Any] = []
    if use_trt and cache_dir is not None:
        timing_dir = timing_cache_dir if timing_cache_dir is not None else cache_dir
        providers.append(
            (
                "TensorrtExecutionProvider",
                {
                    "trt_engine_cache_enable": True,
                    "trt_engine_cache_path": str(cache_dir),
                    "trt_timing_cache_enable": True,
                    "trt_timing_cache_path": str(timing_dir),
                    # Reuse a timing cache even if the GPU clocks drifted
                    # between runs; without this ORT discards it as unsafe and
                    # the shared cache never actually gets used.
                    "trt_force_timing_cache": True,
                    "trt_builder_optimization_level": builder_optimization_level,
                    # Deliberately FP32; see the module docstring.
                    "trt_fp16_enable": TRT_FP16,
                    **(profiles or {}),
                },
            )
        )
    providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def float_to_pcm16(samples: np.ndarray) -> bytes:
    """Convert float audio in [-1, 1] to little-endian 16-bit PCM bytes."""
    clipped = np.clip(np.asarray(samples, dtype=np.float32).flatten(), -1.0, 1.0)
    return np.round(clipped * _INT16_MAX).astype("<i2").tobytes()


def phonemes_to_ids(
    phonemes: Sequence[str], id_map: Mapping[str, Sequence[int]]
) -> list[int]:
    """Map phonemes to model input ids.

    Mirrors `piper.phoneme_ids.phonemes_to_ids`: the sequence opens with BOS
    then PAD, each phoneme is followed by a PAD, and it closes with EOS.
    Reimplemented here rather than imported so the runtime does not depend on
    the trainer package and so the convention stays covered by tests.
    Phonemes absent from the map are skipped, matching upstream.
    """
    ids: list[int] = []
    ids.extend(id_map[BOS])
    ids.extend(id_map[PAD])
    for phoneme in phonemes:
        mapped = id_map.get(phoneme)
        if mapped is None:
            _LOGGER.warning("Missing phoneme from id map: %s", phoneme)
            continue
        ids.extend(mapped)
        ids.extend(id_map[PAD])
    ids.extend(id_map[EOS])
    return ids


# Phonemes after which a cut sounds like a natural pause, best first.
_CLAUSE_BREAKS = frozenset(",;:.!?")
_WORD_BREAK = " "


def split_phonemes(phonemes: Sequence[str], max_ids: int) -> list[list[str]]:
    """Split one sentence's phonemes into pieces that each fit the engine.

    `phonemes_to_ids` turns n phonemes into at most 2n + 3 ids, and the
    TensorRT engine accepts at most PROFILE_PHONEMES[2]. A longer input does
    not just fail the one request: ONNX Runtime answers a TensorRT run error by
    dropping TensorRT for the rest of the process, and every later sentence then
    runs on the CUDA provider - measured 10x slower (88-95 ms against 9-14 ms)
    and holding more VRAM. Sentences are split upstream, but a run-on with no
    terminal punctuation still reaches this length.

    Each cut lands at the latest clause break (comma and friends) in the back
    half of the window, else the latest word break there, else at the limit, so
    the seam falls where a speaker would pause anyway. Pieces after the first
    lose their leading spaces.

    Args:
        phonemes: One sentence of phonemes, as `phonemize` returns them.
        max_ids: Most ids a piece may map to.

    Returns:
        The pieces in order; one piece (a copy) when the sentence already fits.

    Raises:
        ValueError: If max_ids leaves no room for a phoneme.
    """
    limit = (max_ids - 3) // 2
    if limit < 1:
        raise ValueError(f"max_ids {max_ids} leaves no room for a phoneme")
    rest = list(phonemes)
    pieces: list[list[str]] = []
    while len(rest) > limit:
        cut = _best_cut(rest, limit)
        pieces.append(rest[:cut])
        rest = rest[cut:]
        while rest and rest[0] == _WORD_BREAK:
            rest.pop(0)
    if rest:
        pieces.append(rest)
    return pieces


def _best_cut(phonemes: list[str], limit: int) -> int:
    """Index to cut at: after a clause break, else a word break, else limit."""
    floor = limit // 2
    for breaks in (_CLAUSE_BREAKS, frozenset(_WORD_BREAK)):
        for i in range(limit, floor, -1):
            if phonemes[i - 1] in breaks:
                return i
    return limit


def build_scales(
    alpha: float,
    *,
    noise_scale: float = DEFAULT_NOISE_SCALE,
    noise_w: float = DEFAULT_NOISE_W,
) -> np.ndarray:
    """Build the VITS `scales` input.

    `alpha` carries over from the old ForwardTacotron runner as a duration
    multiplier, which maps directly onto the VITS `length_scale`: above 1.0 is
    slower speech.
    """
    return np.array([noise_scale, alpha, noise_w], dtype=np.float32)


def model_fingerprint(model_path: Path, chunk_size: int = 1 << 20) -> str:
    """Return a short content hash of the model file."""
    digest = hashlib.sha256()
    with open(model_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def _gpu_identity() -> str:
    """Identify CUDA ordinal zero, the default ORT device after visibility filtering."""
    cuda = ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")
    device = ctypes.c_int()
    name = ctypes.create_string_buffer(256)
    major, minor = ctypes.c_int(), ctypes.c_int()
    if (
        cuda.cuInit(0)
        or cuda.cuDeviceGet(ctypes.byref(device), 0)
        or cuda.cuDeviceGetName(name, len(name), device)
        or cuda.cuDeviceComputeCapability(
            ctypes.byref(major), ctypes.byref(minor), device
        )
    ):
        raise RuntimeError("Cannot identify CUDA device zero")
    return f"{name.value.decode()} (sm{major.value}{minor.value})"


def _engine_target() -> dict[str, str]:
    """Return the hardware and software identity shared by compatible voices."""
    import onnxruntime as ort

    return {
        "gpu": _gpu_identity(),
        "tensorrt": importlib.metadata.version("tensorrt-cu13-libs"),
        "onnxruntime": ort.__version__,
    }


def _cache_key(fields: Mapping[str, object]) -> str:
    return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:24]


def engine_cache_dir(models_dir: Path, model_path: Path) -> Path:
    """Group timing caches by target and engines by voice and build settings.

    ORT's graph hash cannot distinguish retrains with identical topology.
    Include weights and config contents so replacing either one invalidates
    both the engines and their saved profile map. Old directories remain
    available if the deployment rolls back.
    """
    target = _cache_key(_engine_target())
    voice = _cache_key(
        {
            "filename": model_path.name,
            "model": model_fingerprint(model_path),
            "config": model_fingerprint(model_path.with_suffix(".onnx.json")),
            "profiles": _profile_bounds(),
            "fp16": TRT_FP16,
            "optimization": BUILDER_OPTIMIZATION_LEVEL,
        }
    )
    return models_dir / "trt_cache" / target / voice


# A graph partitioned into one engine needs no unifying.
_MIN_ENGINES_TO_UNIFY = 2
_PROFILE_CACHE_FILE = re.compile(r"^(?P<graph>.+)_\d+_\d+_(?P<arch>sm\d+)\.profile$")


def unify_profile_cache(cache_dir: Path, *, strict: bool = False) -> int:
    """Make every cached engine's `.profile` hold the whole explicit profile.

    Without this, the engine cache never hits and every start rebuilds both
    engines from scratch. ONNX Runtime decides whether a cached engine still
    fits the session by checking that the provider's `trt_profile_*` map has
    the same NUMBER of entries as the `.profile` file saved beside the engine.
    The provider map is one map for the whole session, covering the inputs of
    every TensorRT subgraph. But each engine's file records only its own
    subgraph's inputs. This graph is partitioned (see the `scales` note
    above), so the counts never match: 8 in the map, against 2 for the encoder
    and 6 for the decoder. The verbose log says "Numbers of dynamic shape
    inputs are not the same", and then the engine is rebuilt.

    Measured on an RTX 4070 Ti, those rebuilds took 30 s per start. The
    builder memory they leave behind is also most of the process's host RAM:
    2.7 GB resident, against 1.4 GB when the engines are deserialized.

    The fix is to rewrite each file as the union of its siblings' entries.
    The sizes then match, the per-input ranges are compared, and the engines
    load from cache. Nothing is trusted that ONNX Runtime does not check
    itself. If the bounds have since changed, the ranges differ and it
    rebuilds, as before, and then writes fresh per-subgraph files that the
    next start unifies again. Files are grouped by graph and GPU architecture,
    so two GPUs sharing a cache are never merged.

    Return the number of files rewritten. Standalone startup tolerates partial
    rewrites because ORT can rebuild. Strict preparation discards the stage
    on any failure so a partial rewrite cannot be published.
    """
    try:
        # Local: flatbuffers is an onnxruntime dependency, and the profile
        # files are its FlexBuffers maps (input name -> [dim, min, max, opt]*).
        from flatbuffers import flexbuffers

        groups: dict[tuple[str, str], list[Path]] = {}
        for path in sorted(cache_dir.glob("*.profile")):
            match = _PROFILE_CACHE_FILE.match(path.name)
            if strict and not match:
                raise ValueError(f"Unrecognized TensorRT profile name: {path.name}")
            if match:
                groups.setdefault((match["graph"], match["arch"]), []).append(path)

        rewritten = 0
        for paths in groups.values():
            if len(paths) < _MIN_ENGINES_TO_UNIFY:
                continue
            maps = [flexbuffers.Loads(p.read_bytes()) for p in paths]
            union: dict[str, Any] = {}
            for entries in maps:
                union.update(entries)
            blob = bytes(flexbuffers.Dumps(union))
            for path, entries in zip(paths, maps, strict=True):
                if entries != union:
                    tmp = path.with_suffix(".profile.tmp")
                    tmp.write_bytes(blob)
                    tmp.replace(path)
                    rewritten += 1
        if rewritten:
            _LOGGER.info(
                "Unified %d cached TensorRT profile file(s) so the engines "
                "load from cache",
                rewritten,
            )
        return rewritten
    except Exception as exc:  # noqa: BLE001 - never block startup
        if strict:
            raise
        _LOGGER.warning("Could not unify the TensorRT profile cache (%s)", exc)
        return 0


SAVED_PROFILES_FILE = "profiles.json"


def _profile_bounds() -> dict[str, list[int]]:
    return {"phonemes": list(PROFILE_PHONEMES), "frames": list(PROFILE_FRAMES)}


def load_saved_profiles(cache_dir: Path) -> dict[str, str] | None:
    """Return the shape profiles a previous start discovered, if still valid.

    Safe to reuse without probing. The cache directory is keyed on the model's
    content, so the internal tensor names cannot have changed, and the bounds
    are stored with the profiles so that changing PROFILE_PHONEMES or
    PROFILE_FRAMES invalidates them. If ONNX Runtime still rejects them (a
    different version partitioning the graph differently, say), `_load`
    forgets them and rediscovers.
    """
    try:
        data = json.loads((cache_dir / SAVED_PROFILES_FILE).read_text("utf-8"))
        profiles = data["profiles"]
        keys = {
            "trt_profile_min_shapes",
            "trt_profile_opt_shapes",
            "trt_profile_max_shapes",
        }
        if (
            data.get("bounds") == _profile_bounds()
            and isinstance(profiles, dict)
            and set(profiles) == keys
            and all(isinstance(v, str) and v for v in profiles.values())
        ):
            return profiles
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def save_profiles(cache_dir: Path, profiles: Mapping[str, str]) -> None:
    """Remember discovered shape profiles for the next start (best effort)."""
    try:
        path = cache_dir / SAVED_PROFILES_FILE
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps({"bounds": _profile_bounds(), "profiles": dict(profiles)}),
            "utf-8",
        )
        tmp.replace(path)
    except OSError as exc:
        _LOGGER.warning("Could not save TensorRT shape profiles (%s)", exc)


def forget_saved_profiles(cache_dir: Path) -> None:
    """Drop saved shape profiles so the next load rediscovers them."""
    try:
        (cache_dir / SAVED_PROFILES_FILE).unlink(missing_ok=True)
    except OSError as exc:
        _LOGGER.warning("Could not remove saved TensorRT shape profiles (%s)", exc)


def session_wants_scales(session: Any) -> bool:
    """Report whether the model takes `scales` at runtime rather than baked in.

    Voices are normally exported with `scales` as a live input, so this is
    usually True. A voice exported with BAKE_SCALES=1 freezes them into the
    graph instead and has no such input; see the note in
    `dataset_tools/export_glados.sh` for why that is not the default.

    Injected test doubles need not implement `get_inputs`.
    """
    get_inputs = getattr(session, "get_inputs", None)
    if get_inputs is None:
        return True
    return any(inp.name == "scales" for inp in get_inputs())


def session_wants_sid(session: Any) -> bool:
    """Report whether the model needs a speaker id with each request.

    Piper's exporter only emits the `sid` input when the checkpoint has more
    than one speaker, so its presence is the reliable signal - the voice config
    can carry a speaker_id_map that the exported graph does not use.

    Injected test doubles need not implement `get_inputs`.
    """
    get_inputs = getattr(session, "get_inputs", None)
    if get_inputs is None:
        return False
    return any(inp.name == "sid" for inp in get_inputs())


def resolve_speaker_id(config: dict[str, Any], speaker: str | int | None) -> int:
    """Map a speaker name to its id using the voice config's speaker_id_map.

    Ids are assigned by first appearance in metadata.csv, so they are a
    property of the trained voice and must be read from its config rather than
    assumed. An unknown name is an error: silently falling back to 0 would
    serve a different character than asked for.

    With no speaker requested, the voice's own `default_speaker` wins over id
    0. Id 0 is whichever speaker happened to appear first in metadata.csv,
    which for the GLaDOS voice is p1 (210 clips) rather than the main Portal 2
    p2 (896). Every evaluation of this voice up to 2026-09-01 unknowingly ran
    as p1, and the resulting occasional mangled word read as an undertrained
    model - two extra training runs went into chasing it. Carrying the default
    in the config keeps it a property of the voice, so a future voice with a
    different speaker layout cannot inherit a wrong default from the server.
    """
    id_map: dict[str, int] = config.get("speaker_id_map") or {}
    if speaker is None:
        speaker = config.get("default_speaker")
    if speaker is None:
        return 0
    if isinstance(speaker, str) and speaker in id_map:
        return int(id_map[speaker])
    if isinstance(speaker, int) or speaker.isdigit():
        return _checked_speaker_id(int(speaker), config, id_map)
    raise ValueError(
        f"Unknown speaker {speaker!r}; voice offers {sorted(id_map) or 'none'}"
    )


def _speaker_count(config: dict[str, Any], id_map: dict[str, int]) -> int | None:
    """How many speakers the voice has, or None if it does not say."""
    count = config.get("num_speakers")
    if isinstance(count, int) and count > 0:
        return count
    if id_map:
        return max(id_map.values()) + 1
    return None


def _checked_speaker_id(
    speaker_id: int, config: dict[str, Any], id_map: dict[str, int]
) -> int:
    """Reject an id the voice has no embedding for.

    An unknown *name* already raises. A numeric id used to bypass that check
    entirely and reach the model, where it indexes the speaker embedding out of
    bounds - surfacing as an inference error on the first request, or worse, a
    silent out-of-range read. Failing here makes it a startup error instead.
    """
    count = _speaker_count(config, id_map)
    if count is not None and not 0 <= speaker_id < count:
        raise ValueError(
            f"Speaker id {speaker_id} out of range; voice has {count} "
            f"speaker(s) (valid ids 0-{count - 1})"
        )
    return speaker_id


def _espeak_phonemizer_class() -> Any:
    """Return piper-tts's EspeakPhonemizer class.

    piper-tts 1.9 renamed its package from ``piper`` to ``piper_tts``. The old
    name still imports, but warns, and goes away in piper 2.0. Prefer the new
    name and fall back to the old one, so either pin works.

    The import is local, and it cannot be otherwise: piper-tts is installed
    with --no-deps from requirements-piper.txt and is absent from the lint and
    test environments, so importing it at module scope would break every
    import of this module.
    """
    # importlib rather than ``from ... import``: ty resolves whichever of the
    # two names the installed piper-tts ships and reports an ignore on the
    # other as unused, which fails the ty job under either pin.
    try:
        module = importlib.import_module("piper_tts.phonemize_espeak")
    except ModuleNotFoundError as err:
        if err.name not in ("piper_tts", "piper_tts.phonemize_espeak"):
            raise
        module = importlib.import_module("piper.phonemize_espeak")
    EspeakPhonemizer = module.EspeakPhonemizer
    return EspeakPhonemizer


class PiperTTSRunner:
    """Synthesize GLaDOS speech from a Piper VITS ONNX model.

    Exposes `run_tts_stream`, the single seam `server.process.GladosProcess`
    depends on, so it drops into the existing Wyoming server unchanged.
    """

    def __init__(
        self,
        models_dir: Path = Path("models"),
        voice_name: str = "glados",
        *,
        use_trt: bool = True,
        session: Session | None = None,
        phonemizer: Any = None,
        phoneme_id_map: dict[str, Sequence[int]] | None = None,
        speaker: str | int | None = None,
        build_dir: Path | None = None,
        prepared_only: bool = False,
    ) -> None:
        """Load the voice, or accept injected collaborators for testing."""
        if prepared_only and (
            not use_trt or build_dir is not None or session is not None
        ):
            raise ValueError("Prepared serving requires a cached TensorRT session")
        self.models_dir = Path(models_dir)
        self.voice_name = voice_name
        self.model_path = self.models_dir / f"{voice_name}.onnx"
        self.config_path = self.models_dir / f"{voice_name}.onnx.json"

        self._phoneme_id_map = phoneme_id_map
        self._phonemizer = phonemizer
        # espeak-ng keeps its translator and voice state in C globals, so two
        # threads inside phonemize() interleave and corrupt each other's output.
        # The server pipelines three syntheses at once (handler keeps one
        # draining, one queued and one blocked on put) and runs each in the
        # default executor, all sharing this one runner - so overlap is the
        # steady state, not a rare race. Inference itself is thread-safe;
        # ONNX Runtime sessions are. Only phonemization needs serialising.
        self._phonemize_lock = threading.Lock()
        self.config: dict[str, Any] = {}
        self.session: Session | None = session

        # Defaults matching the shipped voice. _load overwrites them from the
        # voice config, which is the authority: a voice exported at a different
        # sample rate, phonemized with a different espeak voice, or trained
        # with different inference scales carries all of that in its .json, and
        # hardcoding these meant such a voice was streamed at the wrong rate,
        # phonemized against a language it was never trained on, or run with
        # scales its author did not choose - none of it visible in the logs.
        self.sample_rate = SAMPLE_RATE
        self.espeak_voice = DEFAULT_ESPEAK_VOICE
        self.noise_scale = DEFAULT_NOISE_SCALE
        self.noise_w = DEFAULT_NOISE_W
        self.length_scale = DEFAULT_LENGTH_SCALE

        if self.session is None:
            self._load(
                use_trt=use_trt, build_dir=build_dir, prepared_only=prepared_only
            )
        elif self._phoneme_id_map is None:
            raise ValueError("phoneme_id_map is required when injecting a session")

        self.wants_scales = session_wants_scales(self.session)
        self.wants_sid = session_wants_sid(self.session)
        # Resolve only when the graph actually takes a speaker id. --speaker is
        # documented as ignored by single-speaker voices, but resolving here
        # unconditionally made any unrecognized value a startup crash on a voice
        # that would never have used it.
        self.speaker_id = (
            resolve_speaker_id(self.config, speaker) if self.wants_sid else 0
        )
        if not self.wants_sid and speaker is not None:
            _LOGGER.warning(
                "Ignoring speaker %r: this voice is single-speaker", speaker
            )
        if self.wants_sid:
            # Say which speaker out loud. Asking for none on a multi-speaker
            # voice quietly serves id 0, and on this voice that is p1 - the
            # flattest one - so a misconfigured SPEAKER looks like a bad model
            # rather than a bad setting.
            names = {v: k for k, v in (self.config.get("speaker_id_map") or {}).items()}
            _LOGGER.info(
                "Multi-speaker voice: synthesizing as %s (id %d) of %d",
                names.get(self.speaker_id, "?"),
                self.speaker_id,
                self.config.get("num_speakers", 1),
            )
            if speaker is None:
                default_speaker = self.config.get("default_speaker")
                if default_speaker is None:
                    _LOGGER.warning(
                        "No --speaker/SPEAKER given and this voice declares no "
                        "default_speaker; falling back to id 0, which is only "
                        "whichever speaker came first in the corpus. "
                        "Available: %s",
                        sorted(self.config.get("speaker_id_map") or {}),
                    )
                else:
                    _LOGGER.info(
                        "No --speaker/SPEAKER given; using the voice's "
                        "default_speaker %r. Available: %s",
                        default_speaker,
                        sorted(self.config.get("speaker_id_map") or {}),
                    )

    def _trt_profiles(
        self,
        ort: Any,
        *,
        use_trt: bool,
        cache_dir: Path,
        timing_dir: Path,
    ) -> dict[str, str] | None:
        """Shape profiles for the TensorRT provider, or None to go without.

        Discovered rather than hard-coded. The profile inputs are internal
        tensors (`/Range_output_0` and friends), because the `scales`
        shape-tensor rejection partitions the graph - and their names change on
        every re-export, so asking ONNX Runtime is the only durable way.

        Discovery is iterative: ONNX Runtime names the missing inputs of ONE
        subgraph at a time, so a single pass under-reports. A partial profile
        is worse than none - it was measured slower than no profiles at all -
        so this loops until a probe stops complaining, and gives up entirely
        rather than applying a half-built one.

        Probes never compile: profile validation happens before engine build,
        and a session that is created but never run builds nothing.

        Every failure path returns None, which is exactly how this ran before
        profiles existed, so nothing here can stop the server from serving.
        """
        if not use_trt:
            return None

        # All three bounds are required to make validation fail loudly. Given
        # only a min, the provider logs "Profile shapes validation failed" and
        # silently falls back to implicit profiles, naming nothing.
        # Derived from PROFILE_PHONEMES, not written out. These literals used
        # to be throwaway - the probe existed only to make TensorRT name its
        # missing inputs. The probe is now RETURNED as the live profile set
        # when TensorRT accepts it, so its bounds are the bounds the engine is
        # built for, and they must be the same ones synthesize_ids checks
        # against. Hardcoding them meant widening PROFILE_PHONEMES would move
        # the warning threshold while leaving the engine at 512.
        probe = {
            "trt_profile_min_shapes": f"input:1x{PROFILE_PHONEMES[0]}",
            "trt_profile_opt_shapes": f"input:1x{PROFILE_PHONEMES[1]}",
            "trt_profile_max_shapes": f"input:1x{PROFILE_PHONEMES[2]}",
        }
        try:
            dims = tensor_dims(self.model_path)
            lo_p, opt_p, hi_p = PROFILE_PHONEMES
            lo_f, opt_f, hi_f = PROFILE_FRAMES
            names: list[str] = []

            for _ in range(_PROFILE_DISCOVERY_ROUNDS):
                candidate = probe
                if names:
                    # Prepend `input`. Rebuilding purely from the discovered
                    # names dropped the profile the probe had already supplied
                    # for `input`, so ONNX Runtime rejected the next round
                    # complaining about it again - burning a discovery round
                    # re-learning something already known, and risking the
                    # `if not fresh` bail-out that abandons profiles entirely.
                    profiled = ["input", *names]
                    candidate = {
                        "trt_profile_min_shapes": profile_for(
                            profiled, dims, lo_p, lo_f
                        ),
                        "trt_profile_opt_shapes": profile_for(
                            profiled, dims, opt_p, opt_f
                        ),
                        "trt_profile_max_shapes": profile_for(
                            profiled, dims, hi_p, hi_f
                        ),
                    }
                    if not all(candidate.values()):
                        _LOGGER.warning(
                            "No declared shape for one of %d profile inputs; "
                            "continuing without profiles",
                            len(names),
                        )
                        return None
                try:
                    # Mirror the real session's options. A bare probe builds
                    # without the engine cache, timing cache or builder level,
                    # and that build can fail ("Could not find any
                    # implementation for node") where the real one succeeds -
                    # making discovery flaky and silently dropping us back to
                    # per-shape recompiles. Whatever this validates is exactly
                    # what will run, and the engine it builds is cached for it.
                    ort.InferenceSession(
                        str(self.model_path),
                        providers=build_providers(
                            cache_dir,
                            use_trt=True,
                            timing_cache_dir=timing_dir,
                            profiles=candidate,
                        ),
                    )
                except Exception as exc:  # noqa: BLE001 - message is the payload
                    discovered = missing_profile_inputs(str(exc))
                    fresh = [n for n in discovered if n not in names]
                    if not fresh:
                        _LOGGER.warning(
                            "Shape-profile discovery stalled (%s); "
                            "continuing without profiles",
                            str(exc).splitlines()[0][:120],
                        )
                        return None
                    names.extend(fresh)
                    continue

                if not names:
                    # Reaching here means the probe was ACCEPTED, and the probe
                    # is itself a profile set (input 1x8/1x128/1x512) - not an
                    # empty one. So this is "TensorRT wanted no inputs beyond
                    # `input`", not "TensorRT wants no profiles".
                    #
                    # Returning None here threw that working set away and left
                    # the real session on implicit profiles, which is exactly
                    # the per-request engine rebuild this discovery exists to
                    # prevent (2939 ms per utterance against 9.9 ms). Keep it.
                    _LOGGER.info(
                        "TensorRT accepted the probe profile with no further "
                        "inputs required (phonemes %d-%d)",
                        lo_p,
                        hi_p,
                    )
                    return candidate
                _LOGGER.info(
                    "TensorRT shape profiles set for %d inputs "
                    "(phonemes %d-%d, decoder frames %d-%d)",
                    len(names),
                    lo_p,
                    hi_p,
                    lo_f,
                    hi_f,
                )
                return candidate

            _LOGGER.warning(
                "Shape-profile discovery did not converge in %d rounds; "
                "continuing without profiles",
                _PROFILE_DISCOVERY_ROUNDS,
            )
            return None
        except Exception as exc:  # noqa: BLE001 - never block startup
            _LOGGER.warning("Shape-profile setup failed (%s); continuing without", exc)
            return None

    def _prepared_session(self) -> Any:
        """Validate artifacts before ORT can touch the engine cache."""
        import onnxruntime as ort

        directory = engine_cache_dir(self.models_dir, self.model_path)
        profiles = load_saved_profiles(directory)
        if not profiles or not is_prepared(directory):
            raise RuntimeError(
                f"Missing or invalid prepared engines at {directory}. "
                "Run python -m piper_runtime.build on the serving GPU."
            )
        session = ort.InferenceSession(
            str(self.model_path),
            providers=build_providers(
                directory, timing_cache_dir=directory.parent, profiles=profiles
            ),
        )
        if "TensorrtExecutionProvider" not in session.get_providers():
            raise RuntimeError("Prepared voice requires the TensorRT provider")
        return session

    def _load(
        self, *, use_trt: bool, build_dir: Path | None, prepared_only: bool
    ) -> None:
        """Create the ONNX Runtime session and load the voice config."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Voice model not found: {self.model_path}")

        config = json.loads(self.config_path.read_text(encoding="utf-8"))
        self._phoneme_id_map = config["phoneme_id_map"]
        # Kept so speaker names can be resolved against speaker_id_map.
        self.config = config

        audio = config.get("audio") or {}
        espeak = config.get("espeak") or {}
        inference = config.get("inference") or {}
        self.sample_rate = int(audio.get("sample_rate", SAMPLE_RATE))
        self.espeak_voice = espeak.get("voice") or DEFAULT_ESPEAK_VOICE
        self.noise_scale = float(inference.get("noise_scale", DEFAULT_NOISE_SCALE))
        self.noise_w = float(inference.get("noise_w", DEFAULT_NOISE_W))
        self.length_scale = float(inference.get("length_scale", DEFAULT_LENGTH_SCALE))

        session = (
            self._prepared_session()
            if prepared_only
            else self._open_or_build(use_trt, build_dir)
        )
        self.session = session
        _LOGGER.info("Piper voice loaded, providers: %s", session.get_providers())
        # By default ORT answers any TensorRT run failure by rebuilding the
        # session on the CUDA provider - permanently, and about 6x slower
        # (measured 14 -> 85 ms for a 510-id sentence). One utterance whose
        # decoder length overruns PROFILE_FRAMES would cost every later
        # request that. Strict mode makes the run raise instead, with the
        # TensorRT session left intact; _synthesize_piece splits and retries.
        self._strict_trt = (
            "TensorrtExecutionProvider" in session.get_providers()
            and hasattr(session, "disable_fallback")
        )
        if self._strict_trt:
            session.disable_fallback()

        if self._phonemizer is None:
            self._phonemizer = _espeak_phonemizer_class()()

    def _open_or_build(self, use_trt: bool, build_dir: Path | None) -> Any:
        """Discover profiles and build engines for the builder or legacy server."""
        # Local: importing onnxruntime loads the CUDA libraries with it.
        # Keeping it here is what lets the tests drive this class with an
        # injected session and no GPU stack present.
        import onnxruntime as ort

        cache_dir = self.models_dir
        if build_dir is not None:
            cache_dir = build_dir
            cache_dir.mkdir()
        elif use_trt:
            try:
                cache_dir = engine_cache_dir(self.models_dir, self.model_path)
            except (
                OSError,
                RuntimeError,
                importlib.metadata.PackageNotFoundError,
            ) as exc:
                # Preserve provider fallback on hosts without NVIDIA libraries.
                # An unknown target must never share persistent engine plans.
                _LOGGER.warning(
                    "Cannot identify TensorRT target (%s), using a private cache", exc
                )
                self._private_cache = tempfile.TemporaryDirectory(prefix="glados-trt-")
                cache_dir = Path(self._private_cache.name) / "engines"
            cache_dir.mkdir(parents=True, exist_ok=True)
        timing_dir = cache_dir.parent if build_dir is None else build_dir.parent.parent

        def open_session(profiles: dict[str, str] | None) -> Any:
            return ort.InferenceSession(
                str(self.model_path),
                providers=build_providers(
                    cache_dir,
                    use_trt=use_trt,
                    timing_cache_dir=timing_dir,
                    profiles=profiles,
                ),
            )

        session = None
        saved = load_saved_profiles(cache_dir) if use_trt else None
        if saved is not None:
            # The discovery probes are skipped, not just made cheaper: each
            # probe passes a smaller profile map than the real session, so
            # it rebuilds its engine and rewrites that engine's .profile, which
            # undoes unify_profile_cache before the real session ever opens.
            unify_profile_cache(cache_dir)
            try:
                session = open_session(saved)
            except Exception as exc:  # noqa: BLE001 - rediscover instead
                _LOGGER.warning(
                    "Saved TensorRT shape profiles were rejected (%s); rediscovering",
                    str(exc).splitlines()[0][:120],
                )
                forget_saved_profiles(cache_dir)
        if session is None:
            profiles = self._trt_profiles(
                ort, use_trt=use_trt, cache_dir=cache_dir, timing_dir=timing_dir
            )
            session = open_session(profiles)
            if profiles:
                save_profiles(cache_dir, profiles)
        return session

    def phonemize(self, text: str) -> list[list[str]]:
        """Split text into sentences of phonemes.

        Serialised: see the note on _phonemize_lock. The call is short next to
        synthesis, so this costs little of the pipeline's overlap.
        """
        text = normalize_text(text)
        with self._phonemize_lock:
            return list(self._phonemizer.phonemize(self.espeak_voice, text))

    def to_ids(self, phonemes: list[str]) -> list[int]:
        """Map one sentence of phonemes to model input ids."""
        if self._phoneme_id_map is None:
            raise RuntimeError("Phoneme id map is not loaded")
        return phonemes_to_ids(phonemes, self._phoneme_id_map)

    @property
    def _pad_id(self) -> int:
        """Id of the padding phoneme."""
        if self._phoneme_id_map is None:
            raise RuntimeError("Phoneme id map is not loaded")
        return self._phoneme_id_map[PAD][0]

    def synthesize_ids(self, ids: Sequence[int], alpha: float = 1.0) -> bytes:
        """Run the model over one sentence of ids and return PCM bytes.

        Shapes are passed through as-is within the profile range. Padding to
        fixed buckets used to be necessary because TensorRT recompiled per
        unseen shape; explicit optimization profiles cover the range in one
        engine, so that padding is now pure waste - except below the profile's
        lower bound, where it is what keeps the shape inside the engine.
        """
        if self.session is None:
            raise RuntimeError("Session is not initialized")
        true_length = len(ids)
        if true_length > PROFILE_PHONEMES[2]:
            # Sentences are split upstream, so this is rare - but nothing caps
            # it, and a sentence with no terminal punctuation can run long. The
            # TensorRT engine is built for at most PROFILE_PHONEMES[2] phonemes,
            # so past that the provider has no valid profile. Say so here:
            # otherwise it surfaces as an opaque inference error with no hint
            # that a bound was crossed.
            _LOGGER.warning(
                "Sentence is %d phonemes, above the %d-phoneme shape profile; "
                "TensorRT may reject or rebuild for it",
                true_length,
                PROFILE_PHONEMES[2],
            )
        # The lower bound needs handling too, and its failure mode is worse
        # than the upper bound's: rather than an error, TensorRT silently
        # rebuilds the engine for the unseen shape - the 2939 ms per utterance
        # against 9.9 ms that the profiles exist to prevent. Short sentences
        # are not an edge case for a voice assistant ("Yes." is seven ids with
        # the BOS/EOS markers), so pad up to the minimum rather than warn.
        #
        # input_lengths stays at the true count, so the model masks the padding
        # exactly as it did under the old fixed-bucket scheme and the audio is
        # unchanged.
        padded = list(ids)
        if true_length < PROFILE_PHONEMES[0]:
            padded.extend([self._pad_id] * (PROFILE_PHONEMES[0] - true_length))

        feed: dict[str, np.ndarray] = {
            "input": np.array([padded], dtype=np.int64),
            "input_lengths": np.array([true_length], dtype=np.int64),
        }
        if self.wants_scales:
            # alpha multiplies the voice's own length_scale rather than
            # replacing it: a voice tuned to 1.3 spoke at 1.0 while the
            # other two inference values were read from its config.
            feed["scales"] = build_scales(
                alpha * self.length_scale,
                noise_scale=self.noise_scale,
                noise_w=self.noise_w,
            )
        if self.wants_sid:
            feed["sid"] = np.array([self.speaker_id], dtype=np.int64)
        audio = self.session.run(None, feed)[0]
        return float_to_pcm16(np.asarray(audio))

    @property
    def _warmup_phoneme_id(self) -> int:
        """A voiced phoneme to warm engines with, falling back to padding.

        Padding is nearly silent, so a tensor of pad ids predicts durations
        close to zero and produces a very short waveform. The decoder's input
        length comes from those durations, so warming with padding primes
        engines for output shapes no real utterance ever hits. A vowel gives
        representative durations.
        """
        if self._phoneme_id_map is None:
            raise RuntimeError("Phoneme id map is not loaded")
        for candidate in WARMUP_PHONEMES:
            ids = self._phoneme_id_map.get(candidate)
            if ids:
                return ids[0]
        return self._pad_id

    def warmup(self) -> None:
        """Run one synthesis so the first real request never pays a surprise.

        This used to walk seven phoneme buckets three times each under a
        five-minute budget, because TensorRT recompiled for every unseen shape
        and the stochastic duration predictor produced a new decoder length on
        every pass. That was a workaround for never declaring a shape range:
        with explicit optimization profiles the engine is built once during
        session creation and covers the lot. Measured 275.4s -> 0.4s.

        What remains is a smoke test. It proves inference actually runs before
        the server announces itself, which is worth one synthesis.
        """
        started = time.monotonic()
        phoneme_id = self._warmup_phoneme_id
        self.synthesize_ids([phoneme_id, self._pad_id] * 16)
        _LOGGER.info("Warmup synthesis in %.2fs", time.monotonic() - started)

    def run_tts_stream(self, text: str, alpha: float = 1.0) -> Iterator[bytes]:
        """Yield PCM for each sentence as it is synthesized.

        Sentence-level granularity replaces the old vocoder windowing: VITS
        synthesizes a whole utterance in one pass, so the earliest point audio
        can be emitted is per sentence. The server's sentence-boundary detector
        already feeds text in at this granularity when streaming.
        """
        if not text.strip():
            return
        for phonemes in self.phonemize(text):
            for piece in split_phonemes(phonemes, PROFILE_PHONEMES[2]):
                for pcm in self._synthesize_piece(piece, alpha):
                    if pcm:
                        yield pcm

    def _synthesize_piece(self, phonemes: list[str], alpha: float) -> list[bytes]:
        """Synthesize one piece, splitting it if TensorRT rejects its shape.

        The phoneme cap is enforced before the run, but the decoder's frame
        count depends on predicted durations and alpha, so it is only known
        inside the model. A piece that overruns PROFILE_FRAMES raises under
        strict mode (see load); halving it at a clause or word break brings
        each half back inside the profile. If that still fails, re-enable ORT's
        own CUDA fallback and retry once: slower for the rest of the process,
        but the audio is delivered, which is what happened before strict mode.
        """
        if not getattr(self, "_strict_trt", False):
            return [self.synthesize_ids(self.to_ids(phonemes), alpha)]
        try:
            return self._synthesize_halving(phonemes, alpha, 0)
        except Exception:
            _LOGGER.warning(
                "TensorRT cannot run a %d-phoneme piece; falling back to CUDA",
                len(phonemes),
                exc_info=True,
            )
            enable_fallback = getattr(self.session, "enable_fallback", None)
            if not callable(enable_fallback):
                raise
            enable_fallback()
            self._strict_trt = False
            return [self.synthesize_ids(self.to_ids(phonemes), alpha)]

    def _synthesize_halving(
        self, phonemes: list[str], alpha: float, depth: int
    ) -> list[bytes]:
        """Run phonemes, halving on failure up to _MAX_RESPLIT_DEPTH times."""
        try:
            return [self.synthesize_ids(self.to_ids(phonemes), alpha)]
        except Exception:
            if depth >= _MAX_RESPLIT_DEPTH or len(phonemes) <= 1:
                raise
            _LOGGER.warning(
                "TensorRT rejected a %d-phoneme piece; splitting it", len(phonemes)
            )
            # split_phonemes budgets (max_ids - 3) // 2 phonemes per piece.
            half = 2 * ((len(phonemes) + 1) // 2) + 3
            out: list[bytes] = []
            for part in split_phonemes(phonemes, half):
                out.extend(self._synthesize_halving(part, alpha, depth + 1))
            return out
