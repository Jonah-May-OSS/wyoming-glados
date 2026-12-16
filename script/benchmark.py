"""Measure a running Wyoming TTS server over TCP with a fixed text corpus."""

import argparse
import asyncio
import json
import statistics
import time
import wave
from contextlib import closing
from pathlib import Path

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

PROMPTS = {
    "short": "Yes.",
    "command": "The living room lights are on.",
    "numbers": "The temperature is 72 degrees and the humidity is 45 percent.",
    "multi": "Your timer has finished. Please check the oven before you leave.",
}


PCM_LIMIT = np.iinfo(np.int16).max


async def send_request(
    writer: asyncio.StreamWriter, text: str, *, stream: bool
) -> None:
    """Send the same text either as one request or as a sequence of words."""
    if stream:
        await async_write_event(SynthesizeStart().event(), writer)
        for word in text.split():
            await async_write_event(SynthesizeChunk(text=word + " ").event(), writer)
        await async_write_event(SynthesizeStop().event(), writer)
    else:
        await async_write_event(Synthesize(text=text).event(), writer)


async def measure(
    host: str, port: int, text: str, *, stream: bool = False
) -> tuple[float, float, bytes]:
    """Time first PCM and AudioStop, rejecting malformed or silent responses."""
    reader, writer = await asyncio.open_connection(host, port)
    with closing(writer):
        start = time.perf_counter()
        await send_request(writer, text, stream=stream)
        first = None
        audio = bytearray()
        started = False
        while True:
            event = await async_read_event(reader)
            if event is None or event.type == "error":
                raise RuntimeError(f"Failed synthesis: {event}")
            if AudioStart.is_type(event.type):
                fmt = AudioStart.from_event(event)
                if started or (fmt.rate, fmt.width, fmt.channels) != (22050, 2, 1):
                    raise ValueError(f"Unexpected audio format: {fmt}")
                started = True
            elif AudioChunk.is_type(event.type):
                if not started:
                    raise ValueError("Missing AudioStart")
                chunk = AudioChunk.from_event(event)
                if chunk.audio and first is None:
                    first = time.perf_counter()
                if (chunk.rate, chunk.width, chunk.channels) != (22050, 2, 1) or len(
                    chunk.audio
                ) % 2:
                    raise ValueError("Invalid PCM chunk")
                audio.extend(chunk.audio)
            elif AudioStop.is_type(event.type):
                end = time.perf_counter()
                if stream:
                    stopped = await async_read_event(reader)
                    if stopped is None or not SynthesizeStopped.is_type(stopped.type):
                        raise ValueError("Missing SynthesizeStopped after AudioStop")
                break
            else:
                raise ValueError(f"Unexpected event: {event.type}")
    await writer.wait_closed()
    if first is None or not any(audio) or len(audio) % 2:
        raise ValueError("Missing, silent or incomplete PCM")
    return (first - start) * 1000, (end - start) * 1000, bytes(audio)


async def capture(host: str, port: int, folder: Path, repeats: int) -> None:
    """Save paired single-request and streamed audio for listening and ASR."""
    folder.mkdir(parents=True, exist_ok=False)
    prompts = {
        **PROMPTS,
        "long": "When you leave the house this morning, remember to close the windows in the kitchen, turn off the lights in the hallway, pick up the blue notebook from the table, and take an umbrella because the weather forecast says it will rain all afternoon.",
    }
    for name, text in prompts.items():
        for stream in (False, True):
            for index in range(repeats):
                async with asyncio.timeout(60):
                    _, _, pcm = await measure(host, port, text, stream=stream)
                path = folder / f"{name}-{'stream' if stream else 'plain'}-{index}.wav"
                with wave.open(str(path), "wb") as wav:
                    wav.setparams((1, 2, 22050, 0, "NONE", "not compressed"))
                    wav.writeframes(pcm)
                samples = np.frombuffer(pcm, dtype="<i2")
                print(
                    json.dumps(
                        {
                            "file": path.name,
                            "text": text,
                            "seconds": len(samples) / 22050,
                            "clipped": int(
                                np.count_nonzero(
                                    (samples <= -PCM_LIMIT) | (samples >= PCM_LIMIT)
                                )
                            ),
                        }
                    ),
                    flush=True,
                )


async def main() -> None:
    """Warm each prompt, then report latency distributions and audio duration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10201)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument(
        "--capture",
        type=Path,
        help="Write quality samples to a new directory instead of timing",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Samples per prompt and mode with --capture",
    )
    args = parser.parse_args()
    if args.capture:
        if args.repeats < 1:
            parser.error("Require at least one repeat")
        await capture(args.host, args.port, args.capture, args.repeats)
        return
    if args.runs < 1 or args.warmup < 0:
        parser.error("Require at least one run and nonnegative warmup")
    for name, text in PROMPTS.items():
        rows = []
        for index in range(args.warmup + args.runs):
            async with asyncio.timeout(30):
                row = await measure(args.host, args.port, text)
            if index >= args.warmup:
                rows.append((row[0], row[1], len(row[2]) / 44100))
        first, total, duration = zip(*rows, strict=True)
        print(
            json.dumps(
                {
                    "prompt": name,
                    "runs": len(rows),
                    "first_pcm_ms_p50": statistics.median(first),
                    "first_pcm_ms_p95": float(np.percentile(first, 95)),
                    "complete_ms_p50": statistics.median(total),
                    "complete_ms_p95": float(np.percentile(total, 95)),
                    "audio_seconds_p50": statistics.median(duration),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
