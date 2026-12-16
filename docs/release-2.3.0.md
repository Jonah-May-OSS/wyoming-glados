# GLaDOS 2.3.0 release measurements

The [published images](https://github.com/Jonah-May-OSS/wyoming-glados/releases/tag/2.3.0)
ran on glados-02 (RTX 3050, amd64, FP32, published p2 voice). See
[deployment and rollback](deployment.md) before upgrading a single container.

## Registry and startup

| Docker Hub tag | Compressed layer bytes | Uncached layer transfer |
| --- | ---: | ---: |
| 2.2.0 | 3,200,891,598 | 81.47 s |
| 2.3.0 | 1,446,416,001 | 19.70 s |
| 2.3.0-builder | 3,156,020,428 | 27.78 s |

The server is 54.8% smaller. The builder contains every server layer, so
pulling both on a clean node costs about 3.16 GB, down only 1.4% from 2.2.0.
Sum the amd64 manifest layers once per digest. The transfer column times
one download per layer, three concurrent requests with SHA-256 verification
on the workstation, excluding unpacking. Network conditions varied.

On glados-02, timed SSH plus crictl pull took 72.01 s for the builder first
and 2.31 s for the server with shared layers present. The previous image was
already cached. With pulls complete, the initContainer took about 86 s on
an empty PVC including the voice download, then the server listened about
3 s after container start. On restart the builder reused both engines in
under a second and the server listened in about 3 s. The old process took
about 80 s with the voice already present and about 2 s on restart. The
different download and orchestration costs preclude a cold startup speedup
claim. Kubernetes timestamps have one-second resolution.

## Serving

Follow the [baseline](baseline.md) on loopback. Run 5 warmups and 30 timed
requests per prompt, then repeat with two simultaneous clients per prompt.
Sample process counters after each pass. The table reports the one-client
pass. CPU includes warmups. Peak RSS is the serving process high-water mark,
excluding the separate builder. Each cold column measures the process left
serving after a fresh engine build.

| Metric | 2.2.0 cold | 2.3.0 cold | 2.2.0 cached | 2.3.0 cached |
| --- | ---: | ---: | ---: | ---: |
| RSS, MiB | 2,740 | 1,267 | 1,398 | 1,269 |
| Peak RSS, MiB | 2,844 | 1,438 | 1,443 | 1,437 |
| VRAM, MiB | 1,088 | 780 | 780 | 780 |
| CPU ms per request | 15.29 | 14.00 | 14.71 | 14.21 |

Cached p50 / p95 in milliseconds, one client per connection.

| Prompt | First PCM 2.2.0 | First PCM 2.3.0 | Complete 2.2.0 | Complete 2.3.0 |
| --- | ---: | ---: | ---: | ---: |
| Short | 8.47 / 10.11 | 8.84 / 9.62 | 9.30 / 10.99 | 9.26 / 9.97 |
| Command | 9.43 / 9.97 | 9.73 / 10.94 | 10.64 / 11.85 | 10.33 / 11.53 |
| Numbers | 14.24 / 14.74 | 14.45 / 14.93 | 17.07 / 18.12 | 15.67 / 16.38 |
| Two sentences | 9.41 / 10.48 | 9.96 / 10.72 | 20.48 / 22.44 | 20.36 / 21.57 |

With two clients the cached process used 804 MiB VRAM on both releases.
CPU fell from 14.75 to 13.79 ms per request. Command first PCM p50 went
from 15.72 to 15.54 ms, and numbers from 22.59 to 23.39 ms. Completion
p50 improved on all four prompts. First PCM varied across launches. The
largest single-client cached increase was 0.55 ms. On the initial 2.3.0
launch the same two-sentence prompt reached first PCM in 9.46 ms and
completed in 19.29 ms. Do not infer identical latency from these samples.

## Audio and providers

The packaged server selected p2. Profiling five sentences reproduced the
two TensorRT partitions, one scalar copy to the host and CUDA Range per
sentence. No CPU kernels appeared. The [cuDNN fallback tests](runtime.md#cudnn-fallback-checks)
also covered the RTX 4080. The Compose upgrade, reuse and rollback trials
all returned audio. The 30 Compose captures matched independent Whisper
transcripts in both streaming and single-request modes.

The published server returned 30/30 well-formed 22,050 Hz mono 16-bit WAVs
without clipping. Whisper large-v3-turbo recovered the expected words in
all 30 published captures using the baseline normalization. Durations ranged from 0.72 to 0.82 s (short), 1.60 to
1.73 s (command), 5.00 to 5.32 s (numbers), 3.27 to 3.44 s (two sentences)
and 11.54 to 12.17 s (long). The duration predictor is stochastic. Automated
checks do not establish perceptual equivalence.
