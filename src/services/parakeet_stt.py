import asyncio
import logging
import time
import torch
import numpy as np
import tempfile
import soundfile as sf
import warnings
from typing import AsyncGenerator, Optional

from pipecat.services.stt_service import STTService, STTSettings
from pipecat.processors.frame_processor import FrameDirection
from pipecat.frames.frames import (
    Frame,
    AudioRawFrame,
    InputAudioRawFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
    TranscriptionFrame,
)
from pipecat.utils.time import time_now_iso8601
from src.config.settings import settings

logger = logging.getLogger(__name__)

# Suppress NeMo internal dataloader & lhotse warnings globally
warnings.filterwarnings("ignore", message=".*Lhotse dataloader.*")
warnings.filterwarnings("ignore", message=".*tokenization during data sampling.*")
warnings.filterwarnings("ignore", message=".*pretokenize=True.*")

# Common ASR hallucination / noise artifacts from mic feedback
NOISE_ARTIFACTS = {
    "me", "oh", "a", "i", "um", "uh", "mm"
}


class ParakeetSTTService(STTService):
    """
    NVIDIA Parakeet TDT 0.6B v3 Automatic Speech Recognition (ASR) Service for Pipecat.
    Clean turn-based ASR architecture supporting all Pipecat audio & VAD frame types.
    """

    _shared_model = None

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        sample_rate: int = 16000,
        **kwargs,
    ):
        model_name = model_name or settings.PARAKEET_MODEL
        device = device or settings.WHISPER_DEVICE
        super().__init__(
            sample_rate=sample_rate,
            settings=STTSettings(model=model_name, language="en"),
            **kwargs,
        )
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self._audio_buffer = bytearray()
        import collections
        self._pre_roll_buffer = collections.deque(maxlen=15)  # ~450ms pre-roll audio
        self._user_speaking = False
        self._user_id = "user"
        self._lock = asyncio.Lock()

    @classmethod
    def preload(
        cls,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
    ):
        """Pre-load NVIDIA Parakeet TDT model into CUDA GPU memory and freeze parameters once."""
        model_name = model_name or settings.PARAKEET_MODEL
        device = device or settings.WHISPER_DEVICE
        if cls._shared_model is None:
            actual_device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
            logger.info(f"Loading NVIDIA Parakeet TDT model '{model_name}' on device '{actual_device}'...")

            try:
                from nemo.utils import logging as nemo_logging
                nemo_logging.setLevel(logging.ERROR)
            except Exception:
                pass

            import nemo.collections.asr as nemo_asr

            cls._shared_model = nemo_asr.models.ASRModel.from_pretrained(model_name=model_name)
            cls._shared_model.to(actual_device)
            cls._shared_model.eval()

            if hasattr(cls._shared_model, "freeze"):
                cls._shared_model.freeze()

            logger.info("NVIDIA Parakeet TDT model loaded successfully.")
        return cls._shared_model

    async def _transcribe_bytes(self, audio_pcm_bytes: bytes) -> str:
        """Run Parakeet ASR inference on 16kHz 16-bit PCM audio bytes."""
        if not audio_pcm_bytes or len(audio_pcm_bytes) < 3200:
            return ""

        async with self._lock:
            model = self.preload(self.model_name, self.device)
            loop = asyncio.get_running_loop()

            def _infer():
                try:
                    audio_np = np.frombuffer(audio_pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tmp:
                        sf.write(tmp.name, audio_np, 16000, format="WAV", subtype="PCM_16")
                        with torch.inference_mode(), warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            res = model.transcribe([tmp.name], verbose=False)
                            if res and len(res) > 0:
                                item = res[0]
                                if hasattr(item, "text"):
                                    return item.text.strip()
                                return str(item).strip()
                except Exception as e:
                    logger.error(f"Parakeet ASR transcription error: {e}", exc_info=True)
                return ""

            return await loop.run_in_executor(None, _infer)

    async def run_stt(self, audio: bytes) -> AsyncGenerator[Frame | None, None]:
        # Turn-based audio buffering and ASR transcription are cleanly handled in process_frame().
        # Yield empty generator for raw audio chunks to prevent duplicate STT passes.
        if False:
            yield None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        if isinstance(frame, (UserStartedSpeakingFrame, VADUserStartedSpeakingFrame)):
            if not self._user_speaking:
                logger.info("VAD detected USER STARTED SPEAKING.")
                self._user_speaking = True
                self._audio_buffer.clear()
                # Include pre-roll buffer so initial speech before VAD trigger is preserved
                for chunk in self._pre_roll_buffer:
                    self._audio_buffer.extend(chunk)

        elif isinstance(frame, (AudioRawFrame, InputAudioRawFrame)):
            if hasattr(frame, "user_id") and frame.user_id:
                self._user_id = frame.user_id
            if frame.audio:
                self._pre_roll_buffer.append(bytes(frame.audio))
                if self._user_speaking:
                    self._audio_buffer.extend(frame.audio)

        elif isinstance(frame, (UserStoppedSpeakingFrame, VADUserStoppedSpeakingFrame)):
            if self._user_speaking:
                t0_start = time.perf_counter()
                logger.info("VAD detected USER STOPPED SPEAKING.")
                self._user_speaking = False
                audio_data = bytes(self._audio_buffer)
                self._audio_buffer.clear()

                # Push VADUserStoppedSpeakingFrame downstream first so latency collector starts turn t0 timer
                await super().process_frame(frame, direction)

                if audio_data and len(audio_data) >= 3200:
                    t_infer_start = time.perf_counter()
                    text = await self._transcribe_bytes(audio_data)
                    t_infer_end = time.perf_counter()

                    if text:
                        clean_text = text.strip()
                        normalized_text = clean_text.lower().rstrip(".?!")
                        if normalized_text in NOISE_ARTIFACTS:
                            logger.debug(f"Filtered echo/noise artifact: [{clean_text}]")
                            return

                        logger.info(f"Committed Parakeet final transcription turn: [{clean_text}]")
                        
                        audio_dur = (len(audio_data) / 32000.0) * 1000.0
                        turn_ms = max(0.1, (t_infer_end - t0_start) * 1000.0)
                        infer_ms = max(0.1, (t_infer_end - t_infer_start) * 1000.0)

                        # Notify Pipecat STTService base class so LLMUserAggregator receives the turn
                        if hasattr(self, "_handle_transcription"):
                            try:
                                await self._handle_transcription(clean_text, True, self._settings.language)
                            except Exception as e:
                                logger.debug(f"STT handle transcription callback: {e}")

                        tf = TranscriptionFrame(
                            text=clean_text,
                            user_id=self._user_id,
                            timestamp=time_now_iso8601(),
                            language=self._settings.language,
                        )
                        tf.audio_duration_ms = audio_dur
                        tf.stt_turnaround_ms = turn_ms
                        tf.stt_inference_ms = infer_ms

                        await self.push_frame(tf, direction)
                return

        # Always allow parent FrameProcessor/STTService to handle lifecycle frames (StartFrame, etc.)
        await super().process_frame(frame, direction)
