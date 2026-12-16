# Direct TensorRT lab for GLaDOS 3.0.0

This is a Linux amd64 experiment for the published FP32 p2 voice. It leaves
the default server and images unchanged. Use only local, trusted artifacts.
TensorRT plans contain executable code. The standalone replay expects the
caller to verify the engine pair first.

## How the worker runs

The Rust worker owns one pair of TensorRT contexts through a C++ adapter.
It uploads the sequence 0 through 2047 once. The duration engine returns
an int64 frame count. The worker checks it against the 8–2048 profile and
passes that prefix of the sequence to the second engine. Other intermediate
tensors stay on the GPU and bind by name. Device buffers grow on demand.
Both engines run on one stream. The worker reports a rejected duration so
the existing phoneme splitter can retry. There is no CUDA provider fallback
when splitting is exhausted.

The loopback test adapter uses the released Python Wyoming server and a
single serialized worker over pipes. Each request contains one recorded
feed in the [existing format](../../docs/benchmarks/native/feeds.py) prefixed
by its little-endian u32 byte count. The response starts with a little-endian
u32 sample count followed by that many float32 samples. Zero indicates a
failed sentence. The adapter uses the original cache identity and manifest
checks before starting the worker. Standalone replay does not perform them.

## Reproduction

Build in a disposable Linux environment compatible with the runtime.
The lab used Rust 1.100.1, g++ 14, NVIDIA's TensorRT release/10.16 include
directory and CUDA 13 runtime and CRT headers. Set TRT_INCLUDE, CUDA_INCLUDE
and CUDART (the absolute path to libcudart.so.13), then run from this directory.

```sh
sh build.sh
rustc --edition=2021 --test main.rs -o /tmp/feed-tests
/tmp/feed-tests
```

Use an isolated 2.3.0 container on the same GPU where the 2.3.0 builder
prepared /data. Mount the cache read-only when possible. Copy replay and
lab.py into the same private directory and make replay executable. Use the
activated Python environment from the application root. Start only one
server at a time, restarting each before the timing and capture sequence.

```sh
# Reference
python __main__.py --prepared-only --models-dir /data --streaming --uri tcp://127.0.0.1:10201
# Alternative in a fresh process
PYTHONPATH=. python /tmp/lab.py
```

Copy script/benchmark.py to /tmp and run the following in a separate shell
for each server with MODE set to ref or direct.

```sh
python /tmp/benchmark.py > /tmp/$MODE.bench
python /tmp/benchmark.py --capture /tmp/$MODE-samples > /tmp/$MODE.jsonl
```

Compare files by name and capture order. Both engines have stochastic
duration prediction. Matching the warmup and request order matters.
Sum VmRSS in /proc/PID/status for the server and its worker after capture.
Read per-process VRAM from nvidia-smi. For inference alone, generate the
five feeds with docs/benchmarks/native/feeds.py. Run
`./replay FIRST.engine SECOND.engine /tmp/inputs 35 > /tmp/waves`.
The first measured pass writes length-prefixed float audio. Metrics go to
stderr. The first partition name ends in _0_0_sm86.engine on this GPU.

## Results on glados-02

RTX 3050, 2.3.0 images, p2, identical engine SHA-256 hashes before and after.
The standalone Rust worker took 452–463 ms to load. Three runs of 175 timed
sentences had median RSS 534 MiB and median per-run p50 7.73 ms. The previous
[Rust ORT replay](../../docs/language-evaluation.md) measured 1,223 MiB.

| Full server after 30 captures | Released ORT | Direct |
| --- | ---: | ---: |
| Sum of process RSS, MiB | 1,274 | 603–608 |
| Anonymous RSS, MiB | 786 | 299–301 |
| VRAM, MiB | 824 | 760 |

The final direct run used 69 MiB for Python and 534 MiB for Rust. Summed
RSS can count shared pages twice. The process maps showed libnvinfer and
libcudart in the worker. The parent still imported ORT for cache identity.
These measurements do not predict the compressed size of a future image.

Five warmups then 30 requests per prompt. Times below are milliseconds for
the reference and final direct run. Treat small differences as noise.

| Prompt | First PCM p50 | Completion p50 | Completion p95 |
| --- | ---: | ---: | ---: |
| Short | 8.25 → 8.15 | 8.61 → 8.53 | 9.20 → 9.33 |
| Command | 9.34 → 9.00 | 9.86 → 9.53 | 10.22 → 10.15 |
| Numbers | 14.59 → 14.49 | 15.69 → 15.74 | 18.31 → 18.26 |
| Two sentences | 10.01 → 9.05 | 20.22 → 18.47 | 24.24 → 19.49 |

Two clients issuing 100 simultaneous pairs of commands completed all 200
requests. First PCM p50 was 16.46 ms with ORT and 14.43 ms direct. Summed
CPU time per request was 10.4 and 10.2 ms. At 3x length a 243-phoneme piece
predicted 2,554 frames, split successfully and left the worker ready for
the next short request.

All 30 WAVs matched byte for byte in both direct captures against the same
reference. No samples clipped. Independent Whisper large-v3-turbo recovered
the expected words in all 30 recordings using the baseline normalization.
Retest other GPUs, voices, sustained concurrency and failure recovery before
considering a deployment. Keep the current Python release available.

## What still uses Python

- GLaDOS uses Python for model preparation, cache selection and validation,
  Wyoming, normalization, eSpeak phonemization, speaker mapping, sentence
  splitting, retries and PCM conversion. The worker replaces ORT execution.
  Next, separate cache identity from the ORT import and package only the
  libraries actually required. Measure that image before porting more code.
- [Whisper #1196](https://github.com/Jonah-May-OSS/wyoming-whisper-trt/pull/1196)
  reduced builder size and moved mel kernel preparation into the builder.
  Its Rust wire codec, checkpoint reader and output decoder remain standalone.
  Python still exports models, builds engines, handles Wyoming, prepares
  audio and prompts, manages CUDA and TensorRT and drives greedy decoding.
  The next substantial Rust step is running a complete window against the
  existing engines with the Python transcript checks.
