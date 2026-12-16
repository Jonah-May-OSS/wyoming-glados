# Rust and Go after slimming

## Decision

Use Rust for both major versions, sharing Wyoming framing. Keep Python
releases as the reference. Measure system RAM and compressed image size
first, then CPU and end-to-end latency. Keep model quality and GPU placement
as acceptance checks. Go was a comparison probe only.

## Native inference memory

[Replay harness](https://github.com/Jonah-May-OSS/wyoming-glados/blob/bd44f73967acabfbda651bf4d912497387c296f1/docs/benchmarks/native/README.md), RTX 3050, p2, ORT 1.32.0.
Median of three fresh processes per host, 175 sentence runs per trial.

| Host | Resident MiB | Peak MiB |
| --- | ---: | ---: |
| Python | 1255.3 | 1428.3 |
| Go | 1224.5 | 1399.6 |
| Rust | 1223.3 | 1398.8 |

Rust saved 32 MiB (2.5%) in this experiment. Both native clients called the
same C adapter on five recorded feeds. Python also generated the feeds via
phonemization. No client served TCP. Native output was finite and non-silent.
Profiles showed both TensorRT partitions, a scalar copy and CUDA Range,
with no CPU kernels. Engine hashes stayed unchanged. Repeat with complete
servers before drawing conclusions about speech quality or request latency.

Compressing interpreter, standard library, NumPy and other package files
in separate zstd level 9 streams gave about 72 MB for GLaDOS and 39 MB for
Whisper. This estimate excludes GPU libraries, native ORT and eSpeak.
Some assets must remain and native executables add bytes. Measure the
finished images to determine actual savings.

## GLaDOS 2.3.0

On the [published image](release-2.3.0.md), synthesis without TCP cost
11.92 ms of CPU per utterance. Of that, the worker thread spent 11.31 ms
inside ORT, 0.37 ms in phonemization and 0.16 ms in PCM conversion. The
four prompts ran 30 times after five warmups. The cached server cost
14.21 ms per request including TCP in a separate run. The roughly 2.3 ms
difference includes framing, event loop, scheduling and measurement
variation. A new server would still need to do this work.

The GPU provider and ORT files accounted for about 491 MiB of resident
mappings, Python and other Python extension files about 11 MiB. The other
776 MiB includes anonymous native allocations as well as Python objects.
These groups come from summing Rss in /proc/1/smaps after audio capture.
They cannot predict a port's RSS. The [cuDNN tests](runtime.md#cudnn-fallback-checks)
show why a new host language alone cannot remove the large native stack.

## Whisper 1.5.0

Use the [released builder and server](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/releases/tag/1.5.0)
with base.en FP16, blocking CUDA waits and the repository lamp fixture
decoded by ffmpeg to mono 16 kHz signed 16-bit PCM, then scaled to float32.
Measure the in-process transcribe call with language en. After five warmups,
100 calls gave 16.61 ms wall p50, 17.16 ms p99 and 3.17 ms median process CPU.

In a second 100 calls, wrap Stream.synchronize, Event.synchronize and
cudaMemcpyAsync with perf_counter_ns. Median waits were 8.80 ms and copies
5.43 ms including implicit waits. Subtract these from each call and take
the median to get 2.41 ms of residual wall time. That includes native
dispatch and tokenization. Seven GraphDecoder.issue calls took a combined
0.33 ms per request. All runs returned the expected transcript.

In a disposable process, alternate original, cached, cached, original with
five warmups and 100 timed calls per block. Wrap the current tokenizer's
encode with a process-local 16-entry LRU. This clip exercised only three
distinct special-token encodings. Production code should cache fixed token
IDs per tokenizer and language, excluding user prompts.

| Block | CPU ms per call | Wall p50 ms | Wall p99 ms |
| --- | ---: | ---: | ---: |
| Original | 3.148 | 16.57 | 17.38 |
| Cached | 2.450 | 15.85 | 18.08 |
| Cached | 2.479 | 15.86 | 16.18 |
| Original | 3.202 | 16.56 | 16.82 |

CPU dropped 22% on this clip. The p99 results varied. Repeat on multilingual
models, language switches, initial prompts, silence and long contexts
before shipping anything. This experiment changed neither release.

## Major-version checks

Keep the [ORT C API](https://onnxruntime.ai/docs/get-started/with-c.html)
for GLaDOS and the existing TensorRT engines for Whisper. Benchmark the same
artifacts and GPU in alternating trials. Measure process CPU, RSS, VRAM,
image size, startup and Wyoming p50/p99. Require identical ASR text and
repeat the TTS graph, audio, concurrent-client and fallback checks.
