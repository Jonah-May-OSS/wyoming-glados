"""Tests for the GLaDOS event handler module.

These are unit tests that test the handler logic with mocked dependencies.
"""

import argparse
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.tts import Synthesize, SynthesizeChunk, SynthesizeStart, SynthesizeStop

from server.handler import GladosEventHandler
from server.process import GladosProcess, GladosProcessManager


def _private_attr(obj, attr_name):
    return object.__getattribute__(obj, attr_name)


async def _call_private_async(obj, attr_name, *args, **kwargs):
    method = object.__getattribute__(obj, attr_name)
    return await method(*args, **kwargs)


# ---------------------------------------------------------------------------
# Helper Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(name="mock_cli_args")
def fixture_mock_cli_args():
    """Create mock CLI arguments."""
    args = argparse.Namespace()
    args.streaming = True
    return args


@pytest.fixture(name="mock_wyoming_info")
def fixture_mock_wyoming_info():
    """Create mock Wyoming Info object."""
    return Info(
        tts=[
            TtsProgram(
                name="GLaDOS",
                attribution=Attribution(
                    name="GLaDOS",
                    url="https://github.com/R2D2FISH/glados-tts",
                ),
                installed=True,
                description="GLaDOS TTS",
                version="1.0",
                voices=[
                    TtsVoice(
                        name="default",
                        attribution=Attribution(
                            name="GLaDOS",
                            url="https://github.com/R2D2FISH/glados-tts",
                        ),
                        installed=True,
                        description="Default voice",
                        version="1.0",
                        languages=["en"],
                    )
                ],
            )
        ]
    )


@pytest.fixture(name="mock_process_manager")
def fixture_mock_process_manager():
    """Create a mock process manager."""
    manager = MagicMock(spec=GladosProcessManager)

    # Create a mock process that returns async generator
    async def mock_run_tts(*_args, **_kwargs):
        yield b"audio_data", 22050, 2, 1

    mock_process = MagicMock(spec=GladosProcess)
    mock_process.run_tts = mock_run_tts

    # Make get_process return the mock process
    manager.get_process = AsyncMock(return_value=mock_process)

    return manager


@pytest.fixture(name="handler")
def fixture_handler(mock_cli_args, mock_wyoming_info, mock_process_manager):
    """Create a GladosEventHandler instance for testing."""
    # Create mock reader and writer for AsyncEventHandler
    mock_reader = MagicMock(spec=asyncio.StreamReader)
    mock_writer = MagicMock(spec=asyncio.StreamWriter)

    handler = GladosEventHandler(
        wyoming_info=mock_wyoming_info,
        cli_args=mock_cli_args,
        process_manager=mock_process_manager,
        reader=mock_reader,
        writer=mock_writer,
    )
    # Mock write_event method
    handler.write_event = AsyncMock()
    return handler


# ---------------------------------------------------------------------------
# GladosEventHandler Initialization Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("configured", "frames"),
    [(None, [1024, 4096, 4096, 17]), (3072, [3072, 3072, 3072, 17])],
)
async def test_pcm_chunk_boundaries(handler, configured, frames):
    """Preserve all stereo frames and restart chunk sizing on each buffer."""
    handler.cli_args.samples_per_chunk = configured
    pcm = bytes(range(256)) * 144 + bytes(range(68))
    for _ in range(2):
        await _call_private_async(handler, "_write_audio", pcm, 22050, 2, 2)
    events = [call.args[0] for call in handler.write_event.call_args_list]
    assert [e.type for e in events] == ["audio-start"] + ["audio-chunk"] * (
        2 * len(frames)
    )
    payloads = [e.payload for e in events[1:]]
    assert [len(data) for data in payloads] == [n * 4 for n in frames] * 2
    assert b"".join(payloads) == pcm * 2


class TestGladosEventHandlerInit:
    """Test the GladosEventHandler initialization."""

    def test_handler_initialization(
        self, mock_cli_args, mock_wyoming_info, mock_process_manager
    ):
        """Test basic handler initialization."""
        mock_reader = MagicMock(spec=asyncio.StreamReader)
        mock_writer = MagicMock(spec=asyncio.StreamWriter)

        handler = GladosEventHandler(
            wyoming_info=mock_wyoming_info,
            cli_args=mock_cli_args,
            process_manager=mock_process_manager,
            reader=mock_reader,
            writer=mock_writer,
        )

        assert handler.cli_args == mock_cli_args
        assert handler.process_manager == mock_process_manager
        assert handler.is_streaming is None
        assert _private_attr(handler, "_synthesize") is None
        assert handler.audio_started is False
        assert handler.sbd is not None


# ---------------------------------------------------------------------------
# Event Handling Tests
# ---------------------------------------------------------------------------


class TestDescribeEvent:
    """Test Describe event handling."""

    @pytest.mark.asyncio
    async def test_describe_event_sends_info(self, handler):
        """Test that Describe event triggers info response."""
        event = Describe().event()

        result = await handler.handle_event(event)

        assert result is True
        handler.write_event.assert_called_once()
        # Verify the info event was sent
        sent_event = handler.write_event.call_args[0][0]
        assert sent_event.type == "info"


class TestSynthesizeEvent:
    """Test Synthesize event handling (non-streaming mode)."""

    @pytest.mark.asyncio
    async def test_synthesize_event_basic(self, handler):
        """Test basic Synthesize event handling."""
        synthesize = Synthesize(text="Hello world", voice=None)
        event = synthesize.event()

        result = await handler.handle_event(event)

        assert result is True
        # Should call write_event multiple times: AudioStart, AudioChunk, AudioStop
        assert handler.write_event.call_count >= 3

    @pytest.mark.asyncio
    async def test_synthesize_removes_asterisks(self, handler):
        """Test that asterisks are removed from text."""
        synthesize = Synthesize(text="*Hello* world*", voice=None)
        event = synthesize.event()

        result = await handler.handle_event(event)

        assert result is True
        # Verify process_manager.get_process was called
        handler.process_manager.get_process.assert_called()

    @pytest.mark.asyncio
    async def test_synthesize_during_streaming_ignored(self, handler):
        """Test that Synthesize events during streaming are ignored."""
        handler.is_streaming = True

        synthesize = Synthesize(text="Hello", voice=None)
        event = synthesize.event()

        result = await handler.handle_event(event)

        assert result is True
        # Should not call process_manager when streaming
        handler.process_manager.get_process.assert_not_called()


class TestStreamingEvents:
    """Test streaming mode event handling."""

    @pytest.mark.asyncio
    async def test_synthesize_start_event(self, handler):
        """Test SynthesizeStart event."""
        stream_start = SynthesizeStart(voice=None)
        event = stream_start.event()

        result = await handler.handle_event(event)

        assert result is True
        assert handler.is_streaming is True
        synthesize_state = _private_attr(handler, "_synthesize")
        assert synthesize_state is not None
        assert synthesize_state.text == ""

        # Clean up the background pipeline task.
        await handler.disconnect()

    @pytest.mark.asyncio
    async def test_synthesize_chunk_event(self, handler):
        """Test SynthesizeChunk event with complete sentence."""
        # First start streaming
        stream_start = SynthesizeStart(voice=None)
        await handler.handle_event(stream_start.event())

        # Reset write_event mock to clear previous calls
        handler.write_event.reset_mock()

        # Send chunk with complete sentence (needs lookahead to next sentence)
        stream_chunk = SynthesizeChunk(text="Hello world. Another")
        event = stream_chunk.event()

        result = await handler.handle_event(event)

        assert result is True

        # Audio is written by the background pipeline; SynthesizeStop flushes it.
        await handler.handle_event(SynthesizeStop().event())

        event_types = [call[0][0].type for call in handler.write_event.call_args_list]
        assert "audio-start" in event_types
        assert "audio-chunk" in event_types

    @pytest.mark.asyncio
    async def test_synthesize_chunk_event_with_long_clause(self, handler):
        """Test that long clauses can be synthesized before sentence end."""
        stream_start = SynthesizeStart(voice=None)
        await handler.handle_event(stream_start.event())

        handler.write_event.reset_mock()

        stream_chunk = SynthesizeChunk(
            text="This is a fairly long opening clause, and the rest can stay buffered"
        )

        result = await handler.handle_event(stream_chunk.event())

        assert result is True

        await handler.handle_event(SynthesizeStop().event())

        event_types = [call[0][0].type for call in handler.write_event.call_args_list]
        assert "audio-start" in event_types
        assert "audio-chunk" in event_types

    @pytest.mark.asyncio
    async def test_synthesize_chunk_incomplete_sentence(self, handler):
        """Test SynthesizeChunk with incomplete sentence."""
        # First start streaming
        stream_start = SynthesizeStart(voice=None)
        await handler.handle_event(stream_start.event())

        # Reset write_event mock
        handler.write_event.reset_mock()

        # Send chunk without sentence boundary
        stream_chunk = SynthesizeChunk(text="Hello")
        event = stream_chunk.event()

        result = await handler.handle_event(event)

        assert result is True
        # Should not have sent audio (no complete sentence)
        handler.write_event.assert_not_called()

        # Clean up the background pipeline task.
        await handler.disconnect()

    @pytest.mark.asyncio
    async def test_synthesize_stop_event_with_text(self, handler):
        """Test SynthesizeStop event with remaining text."""
        # First start streaming
        stream_start = SynthesizeStart(voice=None)
        await handler.handle_event(stream_start.event())

        # Add incomplete text
        stream_chunk = SynthesizeChunk(text="Hello")
        await handler.handle_event(stream_chunk.event())

        # Reset write_event mock
        handler.write_event.reset_mock()

        # Stop streaming
        stream_stop = SynthesizeStop()
        event = stream_stop.event()

        result = await handler.handle_event(event)

        assert result is True
        # Should have sent audio events + SynthesizeStopped
        assert handler.write_event.call_count >= 4

    @pytest.mark.asyncio
    async def test_synthesize_stop_event_without_text(self, handler):
        """Test SynthesizeStop event with no remaining text."""
        # First start streaming
        stream_start = SynthesizeStart(voice=None)
        await handler.handle_event(stream_start.event())

        # Reset write_event mock
        handler.write_event.reset_mock()

        # Stop streaming immediately
        stream_stop = SynthesizeStop()
        event = stream_stop.event()

        result = await handler.handle_event(event)

        assert result is True
        # Should only send SynthesizeStopped
        handler.write_event.assert_called_once()

    @pytest.mark.asyncio
    async def test_streaming_disabled_in_args(self, handler):
        """Test that streaming events are ignored when streaming is disabled."""
        handler.cli_args.streaming = False

        stream_start = SynthesizeStart(voice=None)
        event = stream_start.event()

        result = await handler.handle_event(event)

        assert result is True
        assert handler.is_streaming is None  # Should not have changed


class TestStreamingPipeline:
    """Test the sentence pipelining behavior of streaming mode."""

    @pytest.mark.asyncio
    async def test_sentences_stream_in_order(self, handler):
        """Audio for multiple sentences must be written in sentence order."""
        synthesized: list[str] = []

        def make_run_tts(text, *_args, **_kwargs):
            async def gen():
                synthesized.append(text)
                yield f"pcm:{text}".encode(), 22050, 2, 1

            return gen()

        mock_process = MagicMock(spec=GladosProcess)
        mock_process.run_tts = make_run_tts
        handler.process_manager.get_process = AsyncMock(return_value=mock_process)

        await handler.handle_event(SynthesizeStart(voice=None).event())
        await handler.handle_event(
            SynthesizeChunk(text="First sentence. Second sentence. Trailing").event()
        )
        await handler.handle_event(SynthesizeStop().event())

        assert synthesized == [
            "First sentence.",
            "Second sentence.",
            "Trailing",
        ]

        audio_chunks = [
            call[0][0].payload
            for call in handler.write_event.call_args_list
            if call[0][0].type == "audio-chunk"
        ]
        assert audio_chunks == [
            b"pcm:First sentence.",
            b"pcm:Second sentence.",
            b"pcm:Trailing",
        ]

        # Stream must terminate cleanly: AudioStop before SynthesizeStopped.
        event_types = [call[0][0].type for call in handler.write_event.call_args_list]
        assert event_types[-2:] == ["audio-stop", "synthesize-stopped"]

    @pytest.mark.asyncio
    async def test_sentence_error_keeps_stream_alive(self, handler):
        """A failing sentence sends Error but later sentences still play."""

        def make_run_tts(text, *_args, **_kwargs):
            async def gen():
                if "bad" in text:
                    raise RuntimeError("TTS failed")
                yield f"pcm:{text}".encode(), 22050, 2, 1

            return gen()

        mock_process = MagicMock(spec=GladosProcess)
        mock_process.run_tts = make_run_tts
        handler.process_manager.get_process = AsyncMock(return_value=mock_process)

        await handler.handle_event(SynthesizeStart(voice=None).event())
        await handler.handle_event(
            SynthesizeChunk(text="This one is bad. This one is fine. Next").event()
        )
        await handler.handle_event(SynthesizeStop().event())

        event_types = [call[0][0].type for call in handler.write_event.call_args_list]
        assert "error" in event_types
        assert "audio-chunk" in event_types
        assert event_types[-1] == "synthesize-stopped"

    @pytest.mark.asyncio
    async def test_disconnect_cancels_pipeline(self, handler):
        """Disconnecting mid-stream cancels the drain task."""
        await handler.handle_event(SynthesizeStart(voice=None).event())
        drain_task = _private_attr(handler, "_drain_task")
        assert drain_task is not None

        await handler.disconnect()

        assert drain_task.done()
        assert _private_attr(handler, "_drain_task") is None
        assert _private_attr(handler, "_sentence_queue") is None

    @pytest.mark.asyncio
    async def test_restart_stream_resets_pipeline(self, handler):
        """A second SynthesizeStart replaces the previous pipeline."""
        await handler.handle_event(SynthesizeStart(voice=None).event())
        first_drain = _private_attr(handler, "_drain_task")

        await handler.handle_event(SynthesizeStart(voice=None).event())
        second_drain = _private_attr(handler, "_drain_task")

        assert first_drain is not second_drain
        assert first_drain.done()

        await handler.disconnect()


class TestHandleSynthesize:
    """Test the _handle_synthesize method."""

    @pytest.mark.asyncio
    async def test_handle_synthesize_sends_audio_events(self, handler):
        """Test that _handle_synthesize sends proper audio events."""
        synthesize = Synthesize(text="Test", voice=None)

        result = await _call_private_async(handler, "_handle_synthesize", synthesize)

        assert result is True
        assert handler.write_event.call_count >= 3

        # Check that AudioStart, AudioChunk, and AudioStop were sent
        calls = handler.write_event.call_args_list
        event_types = [call[0][0].type for call in calls]

        assert "audio-start" in event_types
        assert "audio-chunk" in event_types
        assert "audio-stop" in event_types

    @pytest.mark.asyncio
    async def test_handle_synthesize_audio_start_sent_once(self, handler):
        """Test that AudioStart is sent once per synth request by default."""
        synthesize = Synthesize(text="Test", voice=None)

        # First call
        await _call_private_async(handler, "_handle_synthesize", synthesize)
        first_count = handler.write_event.call_count

        handler.write_event.reset_mock()

        # Second call
        await _call_private_async(handler, "_handle_synthesize", synthesize)
        second_count = handler.write_event.call_count

        # Default calls send start/chunk/stop for each independent request.
        assert second_count == first_count

    @pytest.mark.asyncio
    async def test_handle_synthesize_exception_handling(self, handler):
        """Test exception handling in _handle_synthesize."""
        # Make get_process raise an exception
        handler.process_manager.get_process.side_effect = RuntimeError("Test error")

        synthesize = Synthesize(text="Test", voice=None)

        with pytest.raises(RuntimeError):
            await _call_private_async(handler, "_handle_synthesize", synthesize)

    @pytest.mark.asyncio
    async def test_handle_synthesize_tts_error_sends_error_event(self, handler):
        """Test that TTS errors are sent as Error events."""

        # Create a process that raises an exception
        class _FailingAudioIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("TTS failed")

        def mock_run_tts_error(*_args, **_kwargs):
            return _FailingAudioIterator()

        mock_process = MagicMock(spec=GladosProcess)
        mock_process.run_tts = mock_run_tts_error
        handler.process_manager.get_process = AsyncMock(return_value=mock_process)

        synthesize = Synthesize(text="Test", voice=None)

        result = await _call_private_async(handler, "_handle_synthesize", synthesize)

        assert result is True
        # The failure happens before any audio is written, so only an Error
        # event is sent — no AudioStop, since there was no AudioStart to close
        # (previously a stray AudioStop was emitted here).
        assert handler.write_event.call_count == 1
        assert handler.audio_started is False

        # Find the error event
        calls = handler.write_event.call_args_list
        error_found = False
        for call in calls:
            event = call[0][0]
            if event.type == "error":
                error_found = True
                assert "TTS" in event.data["code"]

        assert error_found


class TestErrorHandling:
    """Test error handling in handle_event."""

    @pytest.mark.asyncio
    async def test_exception_in_event_handling_sends_error(self, handler):
        """Test that exceptions are caught and Error events are sent."""
        # Create an event that will trigger an error
        synthesize = Synthesize(text="Test", voice=None)
        event = synthesize.event()

        # Make process_manager raise an exception
        handler.process_manager.get_process.side_effect = RuntimeError("Test error")

        with pytest.raises(RuntimeError):
            await handler.handle_event(event)

        # Should have sent an Error event before re-raising
        error_sent = False
        for call in handler.write_event.call_args_list:
            if call[0][0].type == "error":
                error_sent = True
                break

        assert error_sent


class TestUnknownEvents:
    """Test handling of unknown or unsupported events."""

    @pytest.mark.asyncio
    async def test_unknown_event_type_returns_true(self, handler):
        """Test that unknown event types return True without errors."""
        # Create a generic event that's not a recognized type
        event = Event(type="unknown", data={})

        result = await handler.handle_event(event)

        assert result is True
        # Should not have called write_event
        handler.write_event.assert_not_called()


class TestPrefetchBound:
    """The maxsize=1 sentence queue is what keeps GPU work bounded."""

    @staticmethod
    def _counting_process(release):
        live = {"now": 0, "peak": 0}

        async def run_tts(*_args, **_kwargs):
            live["now"] += 1
            live["peak"] = max(live["peak"], live["now"])
            try:
                await release.wait()
                yield b"pcm", 22050, 2, 1
            finally:
                live["now"] -= 1

        process = MagicMock(spec=GladosProcess)
        process.run_tts = run_tts
        return process, live

    async def test_prefetch_is_bounded_at_three(self, handler):
        """One draining, one queued, one blocked on put - all synthesizing.

        A sentence being drained has NOT finished synthesizing, so the ceiling
        is three, not the two you get from counting queue slots.
        """
        release = asyncio.Event()
        process, live = self._counting_process(release)
        handler.process_manager.get_process = AsyncMock(return_value=process)

        await _call_private_async(handler, "_start_pipeline")
        feed = asyncio.create_task(
            _feed_sentences(handler, [f"s{i}." for i in range(8)])
        )
        for _ in range(50):
            await asyncio.sleep(0)

        assert live["peak"] == 3, f"prefetch ceiling moved to {live['peak']}"

        release.set()
        feed.cancel()
        await _call_private_async(handler, "_cancel_pipeline")


async def _feed_sentences(handler, sentences):
    """Enqueue sequentially, as the stream-chunk handler does."""
    for sentence in sentences:
        await _call_private_async(handler, "_enqueue_sentence", sentence)
