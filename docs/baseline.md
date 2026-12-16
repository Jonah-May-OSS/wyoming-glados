# Wyoming-GLaDOS baseline, 2026-12-15

The isolated glados-02 lab pod ran commit `46bd043` on an RTX 3050 with
the 2.2.0 image's dependencies (3,200,899,160 compressed bytes, amd64).
The source was copied into the pod, so the size is for the published image.
The image index digest was
`sha256:a5ce31030a6870d05257b76641d073780279f365b4a3159e7ae02af012e5fbe0`.
The voice and config matched the SHA-256 digests for `voice-2026.11.07`.

Both launches selected p2 (ID 2), with TensorRT 10.16.1.11 first in ONNX
Runtime 1.32.0's provider list, followed by CUDA and CPU. Two FP32 engine
files totaled 84.47 MB. The logs recorded no provider fallback errors.
Profiling individual nodes remains a separate check.

| Metric | Built at startup | Restart with cached engines |
| --- | ---: | ---: |
| Launch to listening, voice already present | 75.17 s | 2.06 s |
| Peak RSS | 2,858 MiB | 1,444 MiB |
| RSS after requests | 2,589 MiB | 1,287 MiB |
| VRAM after requests | 1,088 MiB | 782 MiB |
| Server CPU per request | 15.07 ms | 14.71 ms |

Start with an empty model directory and fetch the voice once. Run the server
and client on the same host, then restart only the server and repeat the
client with the same model directory.

```sh
python download.py --model-dir /tmp/models
python __main__.py --models-dir /tmp/models --streaming --uri tcp://127.0.0.1:10201
# In a second shell
python script/benchmark.py --warmup 5 --runs 30
```

The client opens a new loopback TCP connection for each utterance. Timings
start immediately before sending Synthesize and end at the first nonempty PCM
chunk or AudioStop. Each cell gives p50 / p95 in milliseconds.

| Prompt | Built, first PCM | Cached, first PCM | Built, complete | Cached, complete |
| --- | ---: | ---: | ---: | ---: |
| Short | 8.79 / 9.54 | 8.45 / 9.33 | 9.49 / 10.17 | 9.30 / 10.28 |
| Command | 9.50 / 9.99 | 9.45 / 10.07 | 10.63 / 11.20 | 10.60 / 11.42 |
| Numbers | 14.52 / 15.53 | 14.38 / 15.06 | 17.51 / 19.75 | 17.16 / 18.80 |
| Two sentences | 9.63 / 10.21 | 9.36 / 9.86 | 21.01 / 21.86 | 20.32 / 21.74 |

Measure VmRSS and VmHWM in the server's `/proc/<pid>/status` and GPU memory
with `nvidia-smi`. CPU is the change in server user plus system ticks in
`/proc/<pid>/stat`, divided by ticks per second and all 140 requests including
warmups. Startup was sampled every 50 ms from process launch to the listening
log. The client checked 22,050 Hz mono 16-bit audio and rejected empty or
all-zero responses. These checks do not establish perceptual quality.

## Quality

Run `python script/benchmark.py --capture samples > quality.jsonl` against a
streaming-enabled server. Use a new directory for each build. The command
writes three WAVs per prompt for both whole-text and word-by-word requests.
It checks the response format, ordering, nonempty PCM and stream termination.
Compare the WAVs and the JSON lines before and after changes. Keep recordings
outside the image and repository.

On glados-02 the voice selected p2 (ID 2). All 30 recordings had 22,050 Hz
mono 16-bit audio, with zero samples at or beyond +/-32767. Whisper
`large-v3-turbo` on CPU (English, temperature zero, no previous text) recovered
all expected words in order after lowercasing, removing punctuation and
expanding % to percent. This catches omissions and ordering errors. Speaker
selection was checked in the server logs. Listen to paired samples before
accepting changes that could affect timbre or prosody.

| Prompt | Range across both modes, seconds |
| --- | ---: |
| Short | 0.75 to 0.87 |
| Command | 1.66 to 1.80 |
| Numbers | 4.96 to 5.41 |
| Two sentences | 3.29 to 3.41 |
| Long | 11.54 to 11.97 |

## Graph partitioning

On glados-02, enable `SessionOptions.enable_profiling` on the final ORT
session, run the four timing prompts through `PiperTTSRunner.run_tts_stream`
and read `session.end_profiling()`. Compare Node events with a provider in
their args. Use an empty engine directory first, then reopen the same voice
with its saved profiles. Exclude the temporary profile-discovery sessions.

Both traces contained five sentence executions, each with the same four
events in order. The model accepted dynamic phoneme IDs, input length, three
float scales and the p2 speaker ID.

| Operation | Provider | Calls per trace |
| --- | --- | ---: |
| First fused engine | TensorRT | 5 |
| MemcpyToHost of a scalar int64 | TensorRT | 5 |
| Range | CUDA | 5 |
| Second fused engine | TensorRT | 5 |

The only explicit inter-engine copy was 8 bytes per sentence (40 bytes per
trace). This excludes input feeds and returning the finished waveform to
Python. No CPU provider kernels appeared. TensorRT rejected the float scales
as a shape input while parsing Range. Any direct engine path must preserve
the dynamic range and scales, including the voice's stochastic duration.
Simply dropping CUDA would remove a required operation.
