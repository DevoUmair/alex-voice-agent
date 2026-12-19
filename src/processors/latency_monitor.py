import json
import logging
from typing import Optional
from fastapi import WebSocket
from pipecat.processors.frame_processor import FrameProcessor, FrameDirection
from pipecat.frames.frames import (
    Frame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    TranscriptionFrame,
    TextFrame,
    LLMFullResponseEndFrame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from src.core.metrics_collector import LatencyMetricsCollector

logger = logging.getLogger(__name__)


class LatencyMonitorProcessor(FrameProcessor):
    """
    Zero-wait, non-blocking Pipecat FrameProcessor that monitors pipeline timestamps
    for VAD, STT, LLM, TTS, and Transport stages and pushes metrics updates to client.
    """

    def __init__(
        self,
        collector: LatencyMetricsCollector,
        websocket: Optional[WebSocket] = None,
        llm_context: Optional[object] = None,
        stt_provider: str = "parakeet",
        stt_model: str = "nvidia/parakeet-tdt-0.6b-v3",
        llm_provider: str = "anthropic",
        llm_model: str = "claude-3-5-sonnet-20241022",
        tts_provider: str = "chatterbox",
        tts_model: str = "chatterbox-turbo-350m",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.collector = collector
        self.websocket = websocket
        self.llm_context = llm_context
        self.stt_provider = stt_provider
        self.stt_model = stt_model
        self.llm_provider = llm_provider
        self.llm_model = llm_model
        self.tts_provider = tts_provider
        self.tts_model = tts_model
        self._bot_speaking = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, VADUserStartedSpeakingFrame):
            if self._bot_speaking:
                logger.info("Barge-in / User interruption detected!")
                self.collector.mark_interrupted()
                self._bot_speaking = False

        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            logger.debug("LatencyMonitor: VADUserStoppedSpeakingFrame -> start_new_turn (t0)")
            if not self.collector.current_turn or self.collector.current_turn.t4_first_audio_sent > 0:
                self.collector.start_new_turn(vad_stop_delay_ms=300.0)

        elif isinstance(frame, TranscriptionFrame):
            if frame.text and self.collector.current_turn:
                audio_dur_ms = getattr(frame, "audio_duration_ms", len(frame.text) * 150.0)
                turnaround_ms = getattr(frame, "stt_turnaround_ms", 0.0)
                inference_ms = getattr(frame, "stt_inference_ms", 0.0)
                self.collector.record_stt(
                    provider=self.stt_provider,
                    model=self.stt_model,
                    audio_duration_ms=audio_dur_ms,
                    turnaround_ms=turnaround_ms,
                    inference_ms=inference_ms,
                    user_text=frame.text,
                )
                if self.llm_context and hasattr(self.llm_context, "messages"):
                    self.collector.record_llm_context(self.llm_context.messages)

        elif isinstance(frame, (TextFrame, LLMFullResponseEndFrame)):
            if self.collector.current_turn:
                if isinstance(frame, TextFrame) and frame.text:
                    self.collector.current_turn.assistant_text += frame.text
                self.collector.record_llm_token(
                    provider=self.llm_provider,
                    model=self.llm_model,
                )

        elif isinstance(frame, (TTSStartedFrame, TTSAudioRawFrame)):
            self._bot_speaking = True
            if self.collector.current_turn:
                self.collector.record_tts_audio_frame(
                    provider=self.tts_provider,
                    model=self.tts_model,
                )
                self.collector.record_first_audio_sent()

        elif isinstance(frame, TTSStoppedFrame):
            self._bot_speaking = False
            if self.collector.current_turn:
                completed_turn = self.collector.current_turn
                try:
                    from src.utils.serializer import MetricsFrame
                    # Push MetricsFrame downstream to transport.output() for thread-safe WebSocket serialization
                    await self.push_frame(MetricsFrame(data=completed_turn.to_dict()), direction)
                except Exception as e:
                    logger.debug(f"MetricsFrame push notice: {e}")

        # Always push frame downstream immediately to prevent pipeline latency
        await self.push_frame(frame, direction)
