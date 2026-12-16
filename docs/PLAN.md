# Wyoming-GLaDOS runtime slimming

Reduce serving image size, steady and peak RSS, VRAM and CPU while preserving
speech quality, time to first audio and completion latency. Keep the 2.3.0 Python
release as the reference for Rust experiments targeting 3.0.0. Preserve
the Wyoming API. Jetson work is deferred.

## Phase 1 — Measure synthesis and map the graph

- [x] **T1 — Baseline.** Run `python script/benchmark.py` on an isolated GPU
  against main with the published voice and default p2 speaker. Record image
  bytes, cold and cached startup, steady and peak RSS, VRAM, CPU per request,
  first PCM and completion p50/p95. Verify TensorRT is active and the speaker
  is p2. Repeat per prompt with five warmups and 30 timed requests.
  [Measured on glados-02](baseline.md). Restarting with the same two engines
  reduced RSS from 2,589 to 1,287 MiB and VRAM from 1,088 to 782 MiB.
  TensorRT was first in both provider lists and the voice selected p2.
- [x] **T2 — Quality checks.** Save reference samples for short, ordinary,
  numeric, multi-sentence and long text. Check streaming order, sample rate,
  speech duration, clipping, missing words and speaker identity. Compare
  repeated runs to measure the voice's natural variation before judging
  differences. The duration predictor is stochastic.
  All 30 p2 samples passed the [audio and transcript checks](baseline.md#quality).
  Streaming preserved sentence order. The long prompt ranged from 11.54 to
  11.97 seconds across six runs, with no full-scale samples.
- [x] **T3 — Execution providers.** Profile one synthesis per prompt, record
  which subgraphs require CUDA or CPU and which run in TensorRT, and measure
  host/device transfers. Check cold and cached builds produce the same
  partitioning. Include dynamic lengths, scales and multi-speaker inputs.
  Keep FP32 unless the quality and latency checks support a change.
  [Cold and cached traces](baseline.md#graph-partitioning) matched. Each
  sentence used two TensorRT engines, one 8-byte copy to the host and one
  CUDA Range operation. No graph operator ran on the CPU provider.

### Close recap

Phase 1 closed after [#685](https://github.com/Jonah-May-OSS/wyoming-glados/pull/685)
passed hosted and GPU CI. The prepared process used 1,302 MiB less RSS and
306 MiB less VRAM. Preserve both TensorRT partitions and dynamic CUDA Range
while separating preparation from the serving process.

## Phase 2 — Separate preparation from serving

- [x] **T1 — Cache identity.** Validate the voice and config hashes, GPU,
  TensorRT and ORT versions, shape profiles and precision before reuse. Change
  each in isolation to demonstrate invalidation.
  Model basename, voice and config hashes, profile bounds, precision and builder effort now
  select an engine directory under the GPU, TRT and ORT timing cache. Existing
  caches rebuild once. All 404 tests passed. Two fresh RTX 3050 processes used
  p2 and retained both engine timestamps (2.25 and 2.67 s including synthesis).
- [x] **T2 — Prepare once.** Move model download, graph inspection, profile
  discovery and engine generation into an idempotent builder. A second run
  must reuse compatible artifacts. Test incomplete and stale caches.
  Run python -m piper_runtime.build --models-dir /data to prepare and verify
  the voice. On glados-02 with cached timings it took 35.9 s, then 0.53 s
  with no engine rewrites. Deleting one partition triggered a full repair.
  Strict preparation rejects partial profile rewrites. With --local the builder
  kept custom files offline and reused both engines in 0.56 s.
- [x] **T3 — Serving path.** Load the artifacts without graph discovery or
  rebuilding. Verify with a read-only cache, missing artifacts and a long
  utterance that triggers the current split-and-retry path.
  The --prepared-only server started in 2.15 s as an unprivileged user and
  served all ten prompts/modes without modifying the read-only cache. A missing
  manifest failed before startup. A 243-phoneme piece at 3x length split and
  retried successfully on TensorRT. All 422 tests, Ruff and ty passed.

### Close recap

Phase 2 closed after [#686](https://github.com/Jonah-May-OSS/wyoming-glados/pull/686)
passed hosted and GPU CI. On glados-02, preparing p2 separately took 68.8 s.
Compared with 2.2.0 building at startup, the prepared server retained 1,282
instead of 2,777 MiB RSS and 780 instead of 1,088 MiB VRAM. With cached
engines on both sides, RSS fell from 1,391 to 1,282 MiB and VRAM stayed at
780 MiB. Median completion changed by under 0.2 ms on all four prompts.

## Phase 3 — Reduce runtime libraries and CPU

- [x] **T1 — Dependency budget.** Measure loaded libraries and installed size.
  GLaDOS is already torch-free. Its ORT TensorRT provider links to TensorRT 10
  and uses CUDA for parts of the graph. Check the actual dependencies before
  removing any libraries or changing runtime bindings.
  The [library census](runtime.md) found 1,814 MiB of TensorRT builder
  resources absent from the prepared server's mappings. All 30 audio checks
  passed with those files withheld. Retain CUDA and the TensorRT parser.
- [x] **T2 — Lean runtime feasibility.** Test version-compatible engines only
  where the graph permits it. Keep a working fallback for unsupported nodes.
  Require the Phase 1 checks, no unexpected provider fallback and measured
  resource savings before switching the default.
  [Keep full TensorRT](runtime.md#lean-runtime-feasibility). ORT 1.32.0
  rejected the version compatibility option and retried without TensorRT.
  The prepared graph still needs both TensorRT partitions and CUDA Range.
- [x] **T3 — CPU.** Separate GPU waits, ORT thread pools, phonemization and
  PCM delivery costs. Check each change against idle CPU, CPU per utterance,
  first audio and completion times, including concurrent clients.
  [Larger subsequent PCM chunks](runtime.md#pcm-chunk-size) reduced CPU per
  request from 14.71 to 13.64 ms with one client and 14.95 to 13.91 ms with
  two. All 30 p2 audio checks passed. Blocking GPU waits slowed first audio,
  so CUDA and ORT scheduling remain unchanged.

### Close recap

Phase 3 closed after [#687](https://github.com/Jonah-May-OSS/wyoming-glados/pull/687)
passed GPU and hosted checks. PCM framing saved about 7% CPU. Keep full
TensorRT, the CUDA fallback and default wait scheduling. Recheck concurrent
first audio and the cuDNN fallback when packaging.

## Phase 4 — Ship and measure both images

- [x] **T1 — Packaging.** Split builder and runtime requirements and images.
  Verify the runtime starts on prebuilt artifacts without build dependencies.
  Builder and runtime share GPU layers. The amd64 server loaded prepared p2
  with ONNX, TensorRT builder resources and [three cuDNN libraries](runtime.md#cudnn-fallback-checks)
  removed. All 30 RTX 4080 captures passed, as did forced CUDA on both GPUs.
- [x] **T2 — Deployment.** Exercise Compose and an isolated k3s initContainer
  with the same GPU and shared volume. Verify clean builds, cache reuse and
  upgrades. Keep model and speaker selection consistent across containers.
  [Compose and k3s](deployment.md) passed. The RTX 4080 upgraded from 2.2.0,
  reused engines, then served all four prompts on rollback. On glados-02 a
  clean PVC built both engines, the read-only server selected p2 and a pod
  restart reused the manifest. All 30 Compose transcripts matched.
- [x] **T3 — Release checks.** Publish matching tags through CI after approval.
  Compare image size, pull time, startup and all Phase 1 metrics with the
  baseline, including the cost of the first builder pull. Document deployment
  and rollback before closing the phase.
  [2.3.0 release measurements](release-2.3.0.md) on glados-02 show a
  1.45 GB amd64 server (down 55%) sharing every layer with the 3.16 GB
  builder. All 30 transcripts matched. Cached RSS fell from 1,398 to 1,269
  MiB. Completion improved, with some variation in first audio.

### Close recap

Phase 4 closed after [#688](https://github.com/Jonah-May-OSS/wyoming-glados/pull/688)
and the [2.3.0 publication](https://github.com/Jonah-May-OSS/wyoming-glados/actions/runs/49830560119)
passed. The dGPU builder and server shipped for amd64 and arm64. The isolated
RTX 3050 deployment passed cache reuse and all 30 transcript checks.
Compose rollback passed on the RTX 4080.
The JetPack retry published the arm64 manifest for `2.3.0-igpu` (3.71 GB
compressed). Jetson hardware validation remains open. The [Rust evaluation](language-evaluation.md)
informs 3.0.0. Keep 2.3.0 as the Python reference.

## Phase 5 - Direct TensorRT experiments for 3.0.0

- [x] **T1 - Direct p2 inference.** Reuse both verified engines, dynamic
  durations, scales and speaker inputs. Check identical audio, split retries,
  concurrent requests, memory and latency against the 2.3.0 server.
  The [lab worker](https://github.com/Jonah-May-OSS/wyoming-glados/blob/bd44f73967acabfbda651bf4d912497387c296f1/native/direct-trt/README.md) reduced combined RSS from
  1,274 to 603-608 MiB on the RTX 3050. All 30 WAVs matched byte for byte.
  Split recovery and two clients passed. The Python front end remains.
- [x] **T2 - Packaging.** Remove the serving dependency on ORT for cache
  identity. Measure compressed image bytes, startup and memory for a separate
  experimental image. Preserve the existing Python fallback deployment.
  The Rust server and builder use native libraries without an interpreter.
  On the RTX 3050, the server was ready in 1.08 s, RSS fell from 1,287 to
  541 MiB and all 30 WAVs matched. The amd64 server measured 310 MB compressed
  locally (zstd 3). The published 2.3.0 pair remains available for rollback.
- [x] **T3 - Compatibility.** Check additional GPU targets and voices, worker
  failure handling, concurrency and fallback before considering a rollout.
  [GPU checks](rust-validation.md) passed on sm86 and sm89. All four
  speakers, two concurrent clients and the 2.3.0 rollback worked. Missing
  cache and invalid speaker failed before bind. Release builds exit on panic.
- [x] **T4 - Retire the Python application.** Switch serving, preparation,
  benchmarks and application CI to Rust. Verify clean images and keep the
  offline training pipeline separate. Document the JetPack 6 fallback.
  The three amd64 images passed Python file scans. The final pair served
  from a read-only cache. All 23 Rust tests and 144 offline dataset tests
  passed. Only offline training, export and their checks use Python.

### Close recap

Phase 5 closed on 2026-12-16 after the [3.0.0 release](https://github.com/Jonah-May-OSS/wyoming-glados/releases/tag/3.0.0)
from `32efbdf`. Both images were published for amd64 and arm64. The
[published amd64 server](rust-validation.md#published-300-images) passed
ten speech checks and concurrent clients. Its compressed size fell from
1,446 to 280 MB. The 2.3.0 pair remains available for rollback.
