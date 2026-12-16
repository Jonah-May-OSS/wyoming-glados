# GLaDOS 3.0.0 validation

## RTX 3050, Linux, sm86

The isolated server used the same 2.3.0 model, configuration and verified plans
for both runs. We copied the Rust executable and pinned eSpeak library and data
into the test pod, then ran each server separately. The 2.3.0 benchmark client
ran five warmups and 30 timed requests per prompt. Next it recorded three
plain and three streamed requests for each of five prompts. All 30 WAV files
were byte-identical, including the long prompt. The second run used the same
request order because the duration predictor is stochastic.

| Prompt | First PCM p50 (ms), 2.3 → Rust | Completion p50 (ms), 2.3 → Rust |
| --- | ---: | ---: |
| Short | 8.44 → 8.10 | 8.84 → 8.19 |
| Command | 9.46 → 8.90 | 10.06 → 9.06 |
| Numbers | 14.44 → 13.74 | 15.53 → 14.31 |
| Multiple sentences | 9.46 → 8.68 | 19.36 → 17.27 |

After capture, process RSS fell from 1,317,596 to 553,976 KiB and peak RSS
from 1,472,236 to 553,976 KiB. GPU process memory fell from 824 to 760 MiB.
Rust reported readiness after 1.08 s. Two simultaneous clients completed
200 command requests with 14.86 ms median completion. CUDA blocking waits
reduced single-client CPU from 8.8 to 7.0 ms per request but increased median
first audio from 8.68 to 10.13 ms in the 100-command test. We kept the default.

## RTX 4080, Docker Desktop, sm89

The Rust builder compiled two FP32 partitions from local copies of the
published ONNX and JSON. A second invocation reused both plans on a read-only
mount. The Rust image was ready in 0.94 s. Each of p2, p1, potato and dota2
passed discovery, plain and streaming synthesis for five prompts, audio format,
non-silence, clipping and concurrent-client checks. The 2.3.0 application
served from the same Rust-generated read-only cache and passed those checks
with p2. An unknown speaker or missing cache stopped startup before bind.
Unit tests cover failed sentences, split recovery, disconnects and corrupt plans.
A panic in the release binary terminates the process so the deployment can restart it.

The amd64 server and builder measured 310 MB and 3.19 GB of local compressed
content with zstd level 3. The [published 2.3.0 images](release-2.3.0.md)
used level 19. Compare registry sizes only after matching compression.
These checks cover the released four-speaker graph. Other ONNX topologies,
arm64 GPUs and JetPack hardware are unverified.
