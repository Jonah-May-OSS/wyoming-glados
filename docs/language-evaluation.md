# Rust and Go after slimming

## Decision

Keep the Python servers and builders for now. The next experiment worth
running is caching Whisper's fixed special-token encodings. A full language
port would be a major release. No Rust or Go prototype has been benchmarked.
These are host profiles of the released Python stacks on the same RTX 3050.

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

## When to reconsider

For a future native prototype, start with Whisper. Put one complete inference
window behind a narrow interface to the [TensorRT C++ API](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html).
Keep GPU buffers and the token loop on the same side of the interface.
I would try [Rust FFI](https://doc.rust-lang.org/nomicon/ffi.html) first for
explicit ownership of buffers and events. [Go with cgo](https://pkg.go.dev/cmd/cgo)
is also viable with a coarse call per window. GLaDOS can retain the
[ORT C API](https://onnxruntime.ai/docs/get-started/with-c.html) in either case.

Use the same artifacts and GPU in alternating trials. Measure process CPU,
RSS, VRAM, install size, startup and Wyoming p50/p99. Require identical ASR
text and repeat the TTS graph, audio, concurrent-client and fallback checks.
Only pursue a rewrite if a measured savings target still justifies maintaining
a second implementation after the smaller Python experiments.
