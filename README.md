# Wyoming GLaDOS

Serve the GLaDOS VITS voice to Home Assistant over the
[Wyoming protocol](https://github.com/rhasspy/wyoming). [Version 3.0.0](https://github.com/Jonah-May-OSS/wyoming-glados/releases/tag/3.0.0)
uses Rust for text processing, synthesis scheduling, Wyoming and engine
preparation. It calls eSpeak NG for phonemes and TensorRT for GPU inference.
Only the builder uses the ONNX Runtime C API. Neither container needs Python.

On an RTX 3050 the native server used 541 MiB of RSS, down from 1,287 MiB
with 2.3.0. All 30 plain and streamed recordings matched byte for byte.
The amd64 server download fell from 1,446 to 280 MB. Pulling both images
on a new node requires 3.08 GB after accounting for shared layers.
See the [validation results](docs/rust-validation.md) for latency and limitations.

## Run GLaDOS 3.0.0

Use a CUDA 13 capable NVIDIA GPU, a compatible driver, Docker Compose and the
NVIDIA Container Toolkit. Run these commands from the checkout root.

```sh
docker compose -f docker/docker-compose.yaml pull
docker compose -f docker/docker-compose.yaml up -d
docker compose -f docker/docker-compose.yaml logs -f
```

Compose starts `3.0.0-builder` first. It downloads and verifies the published
voice and builds two FP32 engines. Only after it exits successfully does
Compose start `3.0.0`, the Wyoming server. Kubernetes uses the same builder
as an initContainer. If you already have local voice files, follow the
[local migration steps](docs/deployment.md#migrating-a-single-container-installation)
**before starting the builder** to preserve them.

The server opens the models volume read-only, checks the manifest
and warms up before listening on TCP port 10201. Mount only trusted engine
files. Checksums detect changes but do not authenticate the builder.

Set `GLADOS_MODELS`, `GPU_ID`, `GLADOS_PORT`, `VOICE_NAME` or `SPEAKER`
before starting Compose. The default voice uses p2. Direct invocation also
supports `--uri stdio://`, `--uri unix:///path/to/socket`, `--streaming=false`,
`--samples-per-chunk` and `--debug`. Serving always requires a prepared cache.
The native path supports the released four-speaker graph. For a local export
use [the preview script](dataset_tools/serve_glados.sh) to bypass downloads.

## Stable deployment and rollback

The [Compose file](docker/docker-compose.yaml) and [Kubernetes example](examples/glados.yaml)
pin the builder and server together. Back up the model directory before upgrading.
To roll back to the Python pair with the same GPU and voice, run

```sh
docker compose -f docker/docker-compose.yaml down
GLADOS_VERSION=2.3.0 docker compose -f docker/docker-compose.yaml up -d
```

See the [deployment guide](docs/deployment.md). JetPack 6 users should
stay on [2.3.0-igpu](docker/docker-compose-igpu.yaml). No native JetPack 6
image is published.

## Development checks

To build from source, run `docker compose -f docker/docker-compose-github.yaml up --build -d`.
Stop the published pair first if it uses the same directory or port.

```sh
docker buildx build -f docker/Dockerfile --target tests --output type=cacheonly .
bash script/check-gpu.sh
```

The first command runs formatting, Clippy and Rust tests without a GPU.
The second prepares a new voice on an isolated volume and checks real speech
and concurrent requests. For timing or WAV capture on a Linux host, build
the benchmark client and connect it to a running server.

```sh
docker build -f docker/Dockerfile --target benchmark -t glados-benchmark .
docker run --rm --network host glados-benchmark --runs 30
docker run --rm --network host -v "$PWD:/output" glados-benchmark --capture /output/samples
```

The build copies pinned native NVIDIA and ONNX Runtime libraries from the
2.3.0 builder and extracts CUDA headers from a verified archive. It never runs
the donor's interpreter. Rust sources and the native API adapters live in
[native/glados](native/glados).

## Connecting to Home Assistant
### Adding the TTS engine to Home Assistant
1. Go to Settings -> Devices & Services
2. Add Integration -> Wyoming Protocol
3. Enter the IP and Port, click Submit
4. Click Finish if it adds successfully

### Modify the Voice Assist Pipeline to use the new engine
1. Go to Settings -> Voice assistants
2. Select the assistant/pipeline
3. Under Text-to-speech select glados-tts


## Building the voice

Python is only needed for offline voice work. Install the dataset dependencies
with `python -m pip install -r requirements-dataset.txt`. The full training
environment has its own [WSL setup and export guide](dataset_tools/README.md).
Transcripts and audio come from [theportalwiki.com](https://theportalwiki.com),
which publishes hand-written transcripts alongside the original 44.1 kHz WAVs —
so no ASR pass is needed, and cut/unused lines that have no closed-caption entry
in the shipped games are still usable.

```bash
python -m dataset_tools fetch                      # wiki pages + audio
python -m dataset_tools build --max-seconds 20 \
    --multi-speaker --potato-speaker         # normalise, write metadata.csv
dataset_tools/setup_wsl.sh                         # one-time training env
dataset_tools/train_glados.sh                      # fine-tune from LJSpeech
dataset_tools/export_glados.sh                     # checkpoint -> TensorRT-ready ONNX
dataset_tools/serve_glados.sh                      # run it locally
```

Current corpus: **1704 clips / 125.8 minutes** across four speakers.

### Speakers

Pooling every source into one voice averages deliveries that are not alike.
Portal 1 GLaDOS is deliberately flat and affectless, Dota 2 is announcer mode,
and Portal 2 carries the emotional range most people mean by "GLaDOS". Pooled,
the model learns the mean of those and sounds flatter than Portal 2 ever is —
and with Dota 2 at a quarter of the clips, that pull is not small.

Multi-speaker training gives each source its own embedding, so the eras stay
distinct while still sharing one acoustic model across all 125 minutes.

| id | speaker | clips | what it is |
| --- | --- | --- | --- |
| 0 | `p1` | 210 | Portal 1: flat, affectless, early GLaDOS |
| 1 | `potato` | 193 | band-pass filtered — see below |
| 2 | `p2` | 896 | Portal 2 and co-op: the expressive one |
| 3 | `dota2` | 405 | Dota 2 announcer lines |

**The shipped voice defaults to `p2`**, and it says so itself: the config
carries a `default_speaker` field, so the default belongs to the voice rather
than to the server and a future voice with a different speaker layout cannot
inherit this one's answer. Nothing needs setting to get the Portal 2 GLaDOS.

To pick a different speaker, use `--speaker p1` at serve time or the `SPEAKER`
environment variable, which the Docker images read.

Without that default the server would fall back to id 0 - whichever speaker
came first in `metadata.csv`, here `p1` with 210 clips rather than `p2` with
896. Every evaluation of this voice up to 2026-09-01 unknowingly ran as `p1`,
and the occasional mangled word that produced read as an undertrained model.
Two training runs went into chasing it. CI now fails if the published config
carries no `default_speaker`, or if the server does not report synthesizing
as `p2`.

Ids are assigned by first appearance in `metadata.csv`, so they are a property
of the trained voice, not a constant. They are written into the voice config as
`speaker_id_map` and resolved from there **by name** — asking for an unknown
speaker is an error rather than a silent fall back to id 0, which would serve a
different character with nothing in the logs to say so. A numeric id is checked
against the voice's speaker count for the same reason: out of range, it would
otherwise index the speaker embedding out of bounds at the first request.

Both checks apply only to voices whose graph actually takes a speaker id. On a
single-speaker voice `--speaker` is ignored with a warning, never a startup
failure.

Omitting `--multi-speaker` pools everything into one voice and drops the
filtered clips, which is the older single-speaker behaviour.

### PotatOS: the band-pass filtered lines

For much of Portal 2 GLaDOS runs on a potato battery, and every line in that
stretch carries a heavy lo-fi filter. Measured against the clean lines it is a
band-pass: **−32 dB below 300 Hz** (the fundamental of her speaking voice),
**+9 to +12 dB** across 800–4000 Hz, and **−15 to −24 dB** above 8 kHz. Pooled
into one voice the model learns that timbre as a variation it can apply to any
word, and it leaks audibly into unrelated output.

These are detected **acoustically**, by the ratio of low-band to mid-band
energy, not by which wiki chapter they came from. Provenance does not work:
the same filtered scenes also appear on the co-op page and in Chapter 5, and
conversely two files Valve named `potatos_*` are clean because she is back in
her chassis by then. The gate drops **222 clips** and also catches Portal 1's
escape sequence, where she speaks over facility PA speakers — a different
filter with the same problem. Every exclusion is listed in
`filtered_clips.csv`. Tune with `--min-low-mid-db`.

The filter cannot be undone. The sub-300 Hz content is at the noise floor, so
inverting it means applying +32 dB of gain to noise.

**But they need not be thrown away.** The leaking happened because a single
pooled voice had nowhere to put that timbre; a speaker embedding is exactly the
place for it. With `--multi-speaker --potato-speaker` these clips become speaker
`potato` rather than being dropped, so PotatOS is selectable and the timbre
stays bound to that id instead of bleeding onto everything else.

The name is loose: the gate is acoustic, so **25 of the 193 clips are Portal 1's
escape sequence** over facility PA speakers — a different effect that measures
the same. The per-source audit counts those under their originating page, so its
totals will not match the metadata's speaker counts in this mode.

### Excluded: clips whose audio contains sound the transcript does not

The wiki marks non-speech inside the transcript - `[train horn]`,
`[gentle laughter]`, `(phone ringing)`, `(page flip)`. Stripping those markers
cleans the *text*, but the sound is still in the *audio*, so the transcript no
longer describes what is heard. The model then learns that a burst of
non-speech belongs to the surrounding words, and the damage lands on alignment
and the duration predictor rather than on timbre - which surfaces as artifacts
on unrelated output.

Parentheses carried worse cases than brackets, because the wiki uses them for
editorial notes as well: one transcript was `Alternate version of(subtitled as
" ")` over nine seconds of audio, another paired Spanish speech with an English
translation the audio never says. That clip was the corpus's single worst
text-to-audio outlier.

The gate is provenance-based here, unlike the potato filter: the wiki editor
who heard the clip is a better detector of a train horn than any spectral
statistic, and `[sic]` is allowlisted so text-only notes do not cost a clip.
Dashes framing an annotation are consumed with it, since `noises--[train
horn]--` otherwise leaves `-- --` mid-sentence; dashes elsewhere are kept,
because those are GLaDOS interrupting herself. **38 clips** are dropped.

The same pass raised the band-pass gate from -12.0 to -10.0 dB. At -12 the
closest survivor was `fgbgladostransfer15` ("GET YOUR HANDS OFF ME! NO! STOP!
No!") at -11.0 dB, with the next survivor 4 dB above it at -7.0. That gap is a
natural break, so -10.0 drops exactly that one clip.

### Additional voice sources (TODO)

- **Portal 2 beta / cut content.** The 2026 Valve leak includes 2009 Portal 2
  betas with cut GLaDOS lines. The wiki's "unused/alternate" sections already
  cover some of this; datamined audio would add more.
- **[Combine OverWiki: GLaDOS quotes from other games](https://combineoverwiki.net/wiki/GLaDOS/Quotes/Other_games)**
  — Lego Dimensions, Aperture Hand Lab and similar spinoffs, if audio can be
  sourced.
- **Portal: The Uncooperative Cake Acquisition Game** — the board game has
  GLaDOS lines.
- **Peer Review DLC** — covered by the wiki's "Leaderboard responses" section.

## Licence

GPL-3.0-or-later. See [NOTICE.md](NOTICE.md) for attribution and prior notices.
