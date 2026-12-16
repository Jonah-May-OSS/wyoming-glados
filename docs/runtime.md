# GLaDOS serving costs

## Installed and mapped libraries

On glados-02 (RTX 3050), run the 2.2.0 amd64 image from the [baseline](baseline.md)
with the source at 5c80abe. Prepare the default p2 voice, launch with
`--prepared-only --streaming` and run `python script/benchmark.py --capture samples`.
After all 30 responses, intersect absolute paths in `/proc/<server-pid>/maps`
with regular files under each site-packages directory. Sum file lengths once
per path, excluding symlinks. The mapped column counts entire backing files,
including pages the process never touched. Server RSS was 1,281 MiB.

| Directory | Installed MiB | Mapped files MiB |
| --- | ---: | ---: |
| tensorrt_libs | 2,493.1 | 679.4 |
| nvidia/cu13 | 945.1 | 816.1 |
| nvidia/cudnn | 833.8 | 142.4 |
| onnxruntime | 341.9 | 304.6 |
| onnx | 22.1 | 0 |

The prepared process mapped libnvinfer, its plugin and the ONNX parser,
cuBLAS, cuBLASLt, CUDA runtime, cuRAND, NVRTC, cuDNN and cuDNN graph.
Check both provider shared objects with `ldd` as well. The CUDA provider
links cuRAND and cuBLAS, and the TensorRT provider links libnvinfer.so.10,
libnvonnxparser.so.10 and cuDNN. Keep libraries needed by other shapes or
fallback paths even if the sample did not load them.

In a separate disposable pod, withhold the eight TensorRT builder resource
files and their eight symlinks before starting an unprivileged prepared server.
TensorRT remained first, p2 loaded in about 2 s and 30/30 audio format and
streaming checks passed. Exclude these files only from a prepared server
image. The builder still needs them. Verify compressed size in Phase 4.

## Lean runtime feasibility

The 1.32.0 amd64 TensorRT provider references the builder, parser, refitter
and runtime entry points. It links directly to libnvinfer.so.10. Its option
strings include `trt_engine_hw_compatible` (GPU architecture compatibility)
but no version compatibility or lean runtime selection.

On the published voice, pass `{"trt_version_compatible": True}` to the
TensorRT provider in `onnxruntime.InferenceSession` with CUDA second.
The binding reported `Invalid TensorRT EP option: trt_version_compatible`
and attempted a CUDA/CPU retry. Disabling CPU fallback exposed the retry
as a session error. No version-compatible engines were produced by this
probe. A lean wheel cannot satisfy the provider's full library dependency.

Keep the existing provider stack. A direct TensorRT runner would also have
to reproduce dynamic Range, scales, speaker selection and split retries.
Require fresh graph, audio and resource comparisons before changing it.

## CPU and transport

Use the prepared p2 server on loopback with the four [baseline](baseline.md)
prompts. Cycle through the prompts 35 times, excluding the first five rounds
from latency. For two clients, start two simultaneous `measure` calls with
the same text and wait for both before advancing. Divide server user and
system CPU time by all 140 or 280 requests, including warmups.

In a separate instrumented single-client run, subtract the warmup and
accumulate `time.thread_time_ns()` around each call. Of 15.0 ms of server
CPU per request, ORT session.run used 11.82 ms including GPU waits,
phonemization 0.40 ms, PCM conversion 0.17 ms and the handler's asynchronous
audio writes 1.72 ms. The last figure includes event loop work while the
write yielded. It excludes network time spent asleep.

### Alternatives tested

Idle CPU was below one 10 ms tick over two seconds for each uninstrumented
configuration. Setting one ORT intra-op thread or disabling intra-op spinning
used 15.00 or 14.86 ms per single-client request, within the control range
of 14.64 to 15.36 ms. Neither showed a consistent gain with two clients.

Setting CUDA primary context scheduling to blocking sync before ORT startup
cut CPU to 11.64 ms per request, but command first audio rose from 9.36 to
10.66 ms and completion from 10.62 to 11.81 ms. With two clients, command
completion rose from 16.95 to 18.99 ms. Yield scheduling showed a similar
penalty. Keep default scheduling and ORT threads.

### PCM chunk size

A whole sentence buffer is already available when the handler starts sending
it. Keep the first 1,024 samples and group subsequent writes into chunks of
up to 4,096 samples. This changes framing only. Repeat the comparison in
fixed, default, default, fixed order, restarting the process each time.
Use `--samples-per-chunk 1024` for the fixed control.

Mean of two run medians in milliseconds, with first PCM and completion
shown together. CPU is the average cost per request across the two runs.

| Prompt | One fixed | One default | Two fixed | Two default |
| --- | ---: | ---: | ---: | ---: |
| Short | 8.26 / 8.95 | 8.24 / 8.64 | 14.55 / 15.30 | 14.57 / 15.07 |
| Command | 9.30 / 10.46 | 9.28 / 9.90 | 16.09 / 17.47 | 16.67 / 17.26 |
| Numbers | 14.06 / 16.96 | 14.06 / 15.28 | 22.90 / 26.42 | 23.14 / 24.18 |
| Two sentences | 9.61 / 20.71 | 9.53 / 19.41 | 17.03 / 34.90 | 17.02 / 34.57 |
| CPU per request | 14.71 | 13.64 | 14.95 | 13.91 |

Completion improved on all four prompts. First PCM changed by at most
0.08 ms with one client. The largest two-client increase was 0.58 ms on
commands, with overlapping run ranges (15.62 to 16.55 vs 16.21 to 17.12).
The earlier trial measured 16.19 vs 15.99 ms for that case. Recheck
concurrent latency on the packaged image. All 30 p2 captures passed framing
and audio checks with zero clipped samples. The unit test reconstructs the
original PCM byte for byte across two buffers and a partial final chunk.

## cuDNN fallback checks

In a disposable amd64 2.2.0 pod with the Phase 3 code on the RTX 3050,
start a fresh process per experiment. Move one cuDNN library out of the
loader path, run the four timing prompts with `PiperTTSRunner(models_dir,
use_trt=False)`, and restore it before the next run. Require CUDA first
and nonsilent PCM from every sentence. Repeat with the candidate set absent.

* Removing `libcudnn_ops` or `libcudnn_engines_precompiled` broke CUDA Conv.
  Keep both and the lazily loaded runtime compiler, tensor IR and heuristic
  libraries observed in the working CUDA process.
* Removing `libcudnn_adv`, `libcudnn_cnn` and `libcudnn_ext` together saved
  107,095,563 bytes on disk. The published p2 voice passed all four CUDA
  prompts and 30 prepared TensorRT captures with zero clipped samples.
  The packaged amd64 server also passed the forced CUDA test on an RTX 4080.
* Keep all three in the builder and on ARM. Recheck after provider or
  voice changes. Tests cover this VITS graph, not arbitrary custom graphs.
