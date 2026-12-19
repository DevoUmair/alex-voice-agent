import unittest
import sys
import os
import asyncio
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pipecat.frames.frames import (
    LLMTextFrame,
    LLMFullResponseEndFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    InputAudioRawFrame,
    InterimTranscriptionFrame,
    TranscriptionFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from src.services.text_chunker import SentenceChunkerProcessor


class TestSentenceChunkerProcessor(unittest.IsolatedAsyncioTestCase):
    async def test_sentence_chunker_punctuation_split(self):
        chunker = SentenceChunkerProcessor(min_phrase_chars=10)
        pushed_frames = []

        async def mock_push_frame(frame, direction):
            pushed_frames.append(frame)

        chunker.push_frame = mock_push_frame

        # Send token frames
        await chunker.process_frame(LLMTextFrame(text="Hello there"), FrameDirection.DOWNSTREAM)
        await chunker.process_frame(LLMTextFrame(text=", I am Alex"), FrameDirection.DOWNSTREAM)
        await chunker.process_frame(LLMTextFrame(text=". How can I help you today?"), FrameDirection.DOWNSTREAM)

        # Verify initial phrase was pushed
        self.assertGreater(len(pushed_frames), 0)
        self.assertTrue(any("Hello there" in getattr(f, "text", "") for f in pushed_frames))

        # Flush on EndFrame
        await chunker.process_frame(LLMFullResponseEndFrame(), FrameDirection.DOWNSTREAM)
        text_frames = [f for f in pushed_frames if isinstance(f, LLMTextFrame)]
        full_reconstructed = "".join(f.text for f in text_frames)
        self.assertIn("Hello there", full_reconstructed)
        self.assertIn("How can I help you today?", full_reconstructed)


class TestStreamingWhisperSTTService(unittest.IsolatedAsyncioTestCase):
    @patch("src.services.streaming_whisper_stt.WhisperModel")
    async def test_streaming_whisper_stt_flow(self, mock_whisper_cls):
        mock_model = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "Hello world"
        mock_segment.no_speech_prob = 0.05
        mock_model.transcribe.return_value = ([mock_segment], None)
        mock_whisper_cls.return_value = mock_model

        from src.services.streaming_whisper_stt import StreamingWhisperSTTService

        stt = StreamingWhisperSTTService(
            model="distil-medium.en",
            device="cpu",
            inference_interval_secs=0.05,
        )

        pushed_frames = []

        async def mock_push_frame(frame, direction=FrameDirection.DOWNSTREAM):
            pushed_frames.append(frame)

        stt.push_frame = mock_push_frame

        # User starts speaking
        await stt.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)

        # Feed 1 second of non-zero audio (sine wave samples)
        import numpy as np
        samples = (np.sin(np.linspace(0, 440 * 2 * np.pi, 8000)) * 10000).astype(np.int16)
        dummy_audio = samples.tobytes()
        await stt.process_frame(InputAudioRawFrame(audio=dummy_audio, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        await asyncio.sleep(0.1)

        # User stops speaking
        await stt.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

        # Verify committed final transcription frame was pushed
        final_transcription_frames = [f for f in pushed_frames if isinstance(f, TranscriptionFrame)]
        self.assertGreater(len(final_transcription_frames), 0)
        self.assertIn("Hello world", final_transcription_frames[0].text)


if __name__ == "__main__":
    unittest.main()
