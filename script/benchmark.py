"""Measure a running Wyoming TTS server over TCP with a fixed text corpus."""

import argparse
import asyncio
import json
import statistics
import time
from contextlib import closing

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.tts import Synthesize

PROMPTS = {
    "short": "Yes.",
    "command": "The living room lights are on.",
    "numbers": "The temperature is 72 degrees and the humidity is 45 percent.",
    "multi": "Your timer has finished. Please check the oven before you leave.",
}


async def measure(host: str, port: int, text: str) -> tuple[float, float, float]:
    """Time first PCM and AudioStop, rejecting malformed or silent responses."""
    reader, writer = await asyncio.open_connection(host, port)
    with closing(writer):
        start = time.perf_counter()
        await async_write_event(Synthesize(text=text).event(), writer)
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
                audio.extend(chunk.audio)
            elif AudioStop.is_type(event.type):
                end = time.perf_counter()
                break
    await writer.wait_closed()
    if first is None or not any(audio) or len(audio) % 2:
        raise ValueError("Missing, silent or incomplete PCM")
    return (first - start) * 1000, (end - start) * 1000, len(audio) / 44100


async def main() -> None:
    """Warm each prompt, then report latency distributions and audio duration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10201)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1 or args.warmup < 0:
        parser.error("Require at least one run and nonnegative warmup")
    for name, text in PROMPTS.items():
        rows = []
        for index in range(args.warmup + args.runs):
            async with asyncio.timeout(30):
                row = await measure(args.host, args.port, text)
            if index >= args.warmup:
                rows.append(row)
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
