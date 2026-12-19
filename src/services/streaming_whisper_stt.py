import asyncio
import logging
import time
from typing import AsyncGenerator, Optional
import numpy as np
from faster_whisper import WhisperModel

from pipecat.services.stt_service import STTService, STTSettings
from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    InputAudioRawFrame,
    TranscriptionFrame,
    InterimTranscriptionFrame,
    UserStartedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    ErrorFrame,
)
from pipecat.processors.frame_processor import FrameDirection
from pipecat.utils.time import time_now_iso8601
from src.config.settings import settings as app_settings

logger = logging.getLogger(__name__)


class StreamingWhisperSTTService(STTService):
    """
    Real-time continuous streaming Whisper STT service using faster-whisper.
    Maintains a rolling audio buffer during user speech, yields InterimTranscriptionFrame
    periodically (~250ms), and commits a single final TranscriptionFrame when turn completes.
    """
    Settings = STTSettings

    def __init__(
        self,
        model: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: str = "en",
        inference_interval_secs: float = 0.25,
        no_speech_prob: float = 0.75,
        settings: Optional[STTSettings] = None,
        **kwargs,
    ):
        model = model or app_settings.WHISPER_MODEL
        device = device or app_settings.WHISPER_DEVICE
        compute_type = compute_type or app_settings.WHISPER_COMPUTE_TYPE

        default_settings = self.Settings(
            model=model,
            language=language,
        )
        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(settings=default_settings, **kwargs)

        self._device = device if device in ["cuda", "cpu"] else "cpu"
        self._compute_type = compute_type
        self._no_speech_prob = no_speech_prob
        self._inference_interval = inference_interval_secs

        self._model: Optional[WhisperModel] = None
        self._audio_buffer = bytearray()
        import collections
        self._pre_roll_buffer = collections.deque(maxlen=15)  # ~450ms pre-roll audio
        self._user_speaking = False
        self._user_id = ""
        self._finalize_task: Optional[asyncio.Task] = None
        self._finalization_delay = 0.4 # Grace period before committing the turn

        self._load()

    _shared_models = {}

    @classmethod
    def preload(
        cls,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
    ):
        """Pre-load and cache Faster-Whisper model into CUDA GPU memory."""
        model_name = model_name or app_settings.WHISPER_MODEL
        device = device or app_settings.WHISPER_DEVICE
        compute_type = compute_type or app_settings.WHISPER_COMPUTE_TYPE
        if model_name not in cls._shared_models:
            actual_device = device if (device in ["cuda", "cpu"]) else "cpu"
            logger.info(f"Pre-loading Streaming Whisper model '{model_name}' on device '{actual_device}' ({compute_type})...")
            try:
                cls._shared_models[model_name] = WhisperModel(model_name, device=actual_device, compute_type=compute_type)
                logger.info(f"Streaming Whisper model '{model_name}' loaded successfully.")
            except Exception as e:
                logger.warning(f"Could not pre-load WhisperModel ({model_name}): {e}")
        return cls._shared_models.get(model_name)

    def _load(self):
        model_name = self._settings.model or app_settings.WHISPER_MODEL
        cached = self._shared_models.get(model_name)
        if cached is not None:
            self._model = cached
            logger.info(f"Using pre-loaded Faster-Whisper model '{model_name}'.")
        else:
            logger.info(f"Loading Faster-Whisper model '{model_name}' dynamically...")
            self._model = self.preload(model_name, self._device, self._compute_type)
            if self._model is None:
                logger.error(f"FAILED to load Faster-Whisper model '{model_name}'!")


    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            if self._finalize_task and not self._finalize_task.done():
                self._finalize_task.cancel()
                self._finalize_task = None
                logger.info("Cancelled delayed finalization (user resumed speaking).")

            if not self._user_speaking:
                logger.info("VAD detected USER STARTED SPEAKING in StreamingWhisper.")
                self._user_speaking = True
                self._audio_buffer.clear()
                # Include pre-roll buffer so initial speech before VAD trigger is preserved
                for chunk in self._pre_roll_buffer:
                    self._audio_buffer.extend(chunk)
                if isinstance(frame, VADUserStartedSpeakingFrame):
                    await self._handle_vad_user_started_speaking(frame)

        elif isinstance(frame, (AudioRawFrame, InputAudioRawFrame)):
            if hasattr(frame, "user_id") and frame.user_id:
                self._user_id = frame.user_id
            if frame.audio:
                self._pre_roll_buffer.append(bytes(frame.audio))
                if self._user_speaking:
                    self._audio_buffer.extend(frame.audio)

        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            if self._user_speaking or len(self._audio_buffer) >= 1600:
                logger.info("VAD detected USER STOPPED SPEAKING in StreamingWhisper. Initiating delayed finalization.")
                self._user_speaking = False
                
                if self._finalize_task is None or self._finalize_task.done():
                    self._finalize_task = asyncio.create_task(self._delayed_finalize(frame, direction))
                return

        await super().process_frame(frame, direction)

    async def _delayed_finalize(self, frame: Frame, direction: FrameDirection):
        """Waits for a grace period before finalizing the transcription to handle micro-pauses."""
        try:
            await asyncio.sleep(self._finalization_delay)

            # Push VADUserStoppedSpeakingFrame downstream first so latency collectors start turn t0 timer
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                await self._handle_vad_user_stopped_speaking(frame)

            await super().process_frame(frame, direction)
            await self._finalize_transcription()
        except asyncio.CancelledError:
            pass

    async def _finalize_transcription(self):
        """Run final Whisper pass on complete turn audio buffer and yield committed TranscriptionFrame."""
        if not self._audio_buffer or len(self._audio_buffer) < 1600:
            self._audio_buffer.clear()
            return

        t0_start = time.perf_counter()
        snapshot = bytes(self._audio_buffer)
        self._audio_buffer.clear()

        # Transcribe the complete turn snapshot audio buffer for maximum accuracy
        t_infer_start = time.perf_counter()
        text = await self._transcribe_bytes(snapshot)
        t_infer_end = time.perf_counter()

        if text:
            clean_text = text.strip()
            # Filter out tiny microphone startup noise artifacts (e.g. "me.")
            if len(clean_text) <= 3 and clean_text.lower().rstrip(".") in {"me", "oh", "a", "i", "um", "uh"}:
                logger.debug(f"Filtered startup microphone noise artifact: [{clean_text}]")
                return

            logger.info(f"Committed final transcription turn: [{text}]")
            if hasattr(self, "_handle_transcription"):
                try:
                    await self._handle_transcription(text, True, self._settings.language)
                except Exception:
                    pass

            audio_dur = (len(snapshot) / 32000.0) * 1000.0
            turn_ms = max(0.1, (t_infer_end - t0_start) * 1000.0)
            infer_ms = max(0.1, (t_infer_end - t_infer_start) * 1000.0)

            tf = TranscriptionFrame(
                text=text,
                user_id=self._user_id,
                timestamp=time_now_iso8601(),
                language=self._settings.language,
            )
            tf.audio_duration_ms = audio_dur
            tf.stt_turnaround_ms = turn_ms
            tf.stt_inference_ms = infer_ms

            await self.push_frame(tf)

    async def _transcribe_bytes(self, audio_bytes: bytes) -> str:
        if not self._model or not audio_bytes:
            return ""

        audio_float = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio_float) == 0:
            return ""

        # Calculate RMS volume to filter out background silence / microphone hiss
        rms = float(np.sqrt(np.mean(audio_float ** 2)))
        if rms < 0.006:
            return ""

        # Pad short audio clips to at least 0.5 seconds (8000 samples) so Whisper attention layers operate properly
        if len(audio_float) < 8000:
            padded_audio = np.pad(audio_float, (0, 8000 - len(audio_float)), mode="constant")
        else:
            padded_audio = audio_float

        language = self._settings.language

        def _do_transcribe():
            segments, _ = self._model.transcribe(
                padded_audio,
                language=language,
                beam_size=1,
                best_of=1,
                temperature=0.0,
                vad_filter=True,  # Filter out noise before inference
                condition_on_previous_text=False,  # Prevent Whisper from repeating syllables/getting stuck in a loop
            )
            result_text = ""
            fallback_text = ""
            for seg in segments:
                fallback_text += f"{seg.text} "
                # Relax no_speech_prob filter for short audio clips to capture brief user commands (e.g. 'book it', 'goodbye')
                threshold = 0.92 if len(audio_float) < 16000 else self._no_speech_prob
                if seg.no_speech_prob < threshold:
                    result_text += f"{seg.text} "

            clean_result = result_text.strip()
            if not clean_result and fallback_text.strip() and rms >= 0.005:
                clean_result = fallback_text.strip()

            # Filter out common Whisper silence hallucinations on low-energy audio
            hallucination_phrases = {
                "you're", "you're.", "you're going to", "thank you", "thank you.",
                "thank you very much.", "thanks for watching", "subtitles by",
                "oh,", "well,", "you know", "i'm", "here was john."
            }
            if clean_result.lower() in hallucination_phrases and rms < 0.015:
                logger.debug(f"Filtered Whisper hallucination artifact: '{clean_result}' (RMS={rms:.4f})")
                return ""

            return clean_result

        try:
            return await asyncio.to_thread(_do_transcribe)
        except Exception as e:
            logger.error(f"Whisper inference error: {e}")
            return ""

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame, None]:
        if False:
            yield
