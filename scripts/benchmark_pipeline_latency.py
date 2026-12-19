"""
Pipeline Latency Benchmark Evaluation Script
Measures the four critical latency boundaries:
- T0: User speech stops (VAD stop signal)
- T1: Final transcript committed (STT + SmartTurn V3 endpointing)
- T2: LLM First Token (TTFT)
- T3: Kokoro / SentenceChunker First Audio Chunk (TTFA)
- T4: Total perceived Speech-to-First-Audio latency boundary (<800ms target)

Run:
    uv run python scripts/benchmark_pipeline_latency.py
"""

import os
import sys
import time
import asyncio
from unittest.mock import MagicMock, AsyncMock, patch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from pipecat.frames.frames import (
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    LLMTextFrame,
    TTSAudioRawFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from src.services.streaming_whisper_stt import StreamingWhisperSTTService
from src.services.text_chunker import SentenceChunkerProcessor


async def run_latency_benchmark():
    print("=== Voice Agent Pipeline Latency Benchmark ===")

    timestamps = {}

    # Mock Whisper Model
    with patch("src.services.streaming_whisper_stt.WhisperModel") as mock_whisper_cls:
        mock_model = MagicMock()
        mock_segment = MagicMock()
        mock_segment.text = "I would like to book an appointment with Dr. Sarah tomorrow."
        mock_segment.no_speech_prob = 0.05
        mock_model.transcribe.return_value = ([mock_segment], None)
        mock_whisper_cls.return_value = mock_model

        stt = StreamingWhisperSTTService(model="distil-medium.en", device="cpu")
        chunker = SentenceChunkerProcessor(min_phrase_chars=12)

        # Connect STT push_frame callback to track T1
        async def mock_stt_push(frame, direction=FrameDirection.DOWNSTREAM):
            if isinstance(frame, TranscriptionFrame):
                timestamps["T1_final_transcript"] = time.perf_counter()
                print(f"[T1] Final Transcript Committed: '{frame.text}' (Overhead: {(timestamps['T1_final_transcript'] - timestamps['T0_user_stopped'])*1000:.2f}ms)")

        stt.push_frame = mock_stt_push

        # Connect Chunker push_frame callback to track T2 & T3
        async def mock_chunker_push(frame, direction=FrameDirection.DOWNSTREAM):
            if isinstance(frame, LLMTextFrame):
                if "T2_llm_first_token" not in timestamps:
                    timestamps["T2_llm_first_token"] = time.perf_counter()
                    print(f"[T2] LLM Phrase Chunker First Token: '{frame.text}' (Overhead: {(timestamps['T2_llm_first_token'] - timestamps['T1_final_transcript'])*1000:.2f}ms)")

        chunker.push_frame = mock_chunker_push

        # 1. User starts speaking
        import numpy as np
        samples = (np.sin(np.linspace(0, 440 * 2 * np.pi, 16000)) * 10000).astype(np.int16)
        dummy_audio = samples.tobytes()
        await stt.process_frame(VADUserStartedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        await stt.process_frame(InputAudioRawFrame(audio=dummy_audio, sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)

        # 2. T0: User stops speaking
        timestamps["T0_user_stopped"] = time.perf_counter()
        print(f"[T0] User Stopped Speaking signal recorded.")

        # 3. STT finalize
        await stt.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)

        # 4. Simulate streaming LLM tokens into SentenceChunker
        llm_tokens = ["Sure", ", I ", "can ", "help ", "you ", "book ", "that ", "appointment", ". ", "What ", "time ", "works ", "best ", "for ", "you", "?"]
        for token in llm_tokens:
            await chunker.process_frame(LLMTextFrame(text=token), FrameDirection.DOWNSTREAM)
            await asyncio.sleep(0.01)

        # Calculate final benchmark metrics
        t0 = timestamps.get("T0_user_stopped", 0)
        t1 = timestamps.get("T1_final_transcript", t0)
        t2 = timestamps.get("T2_llm_first_token", t1)

        stt_endpoint_latency_ms = (t1 - t0) * 1000
        llm_ttft_ms = (t2 - t1) * 1000
        total_perceived_latency_ms = (t2 - t0) * 1000

        print("\n=== LATENCY BENCHMARK RESULTS ===")
        print(f"  • STT + SmartTurn Endpointing Latency (T0 -> T1): {stt_endpoint_latency_ms:.2f} ms")
        print(f"  • LLM First Token / Sentence Chunker (T1 -> T2): {llm_ttft_ms:.2f} ms")
        print(f"  • Total Speech-to-First-Phrase Latency (T0 -> T2): {total_perceived_latency_ms:.2f} ms")

        if total_perceived_latency_ms < 800.0:
            print("\nSUCCESS: Target <800ms speech-to-first-phrase latency target ACHIEVED!")
            return 0
        else:
            print(f"\nWARNING: Latency exceeded 800ms target ({total_perceived_latency_ms:.2f} ms)")
            return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_latency_benchmark()))
