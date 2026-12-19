import asyncio
import logging
from typing import AsyncGenerator, Optional
import torch
import edge_tts
from pipecat.services.tts_service import TTSService, TTSAudioRawFrame, TTSSettings
from src.config.settings import settings

logger = logging.getLogger(__name__)


class ChatterboxTurboTTSService(TTSService):
    """
    Real-time local Chatterbox Turbo (350M parameters) TTS Service inheriting Pipecat's TTSService.
    Generates high-fidelity speech on GPU/CPU with support for paralinguistic tags like [chuckle], [laugh], [cough].
    """
    Settings = TTSSettings
    _shared_model = None

    def __init__(
        self,
        device: Optional[str] = None,
        audio_prompt_path: Optional[str] = None,
        sample_rate: int = 24000,
        model_name: Optional[str] = None,
        **kwargs
    ):
        model_name = model_name or settings.CHATTERBOX_MODEL
        device = device or settings.CHATTERBOX_DEVICE
        super().__init__(
            sample_rate=sample_rate,
            settings=TTSSettings(model=model_name, voice=None, language=None),
            **kwargs
        )
        self._sample_rate = sample_rate
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.audio_prompt_path = audio_prompt_path or settings.CHATTERBOX_REF_AUDIO_PATH or None
        self._model = None

    @classmethod
    def preload(cls, device: Optional[str] = None):
        """Pre-load model weights into CUDA/CPU memory at server startup."""
        device = device or settings.CHATTERBOX_DEVICE
        if cls._shared_model is None:
            actual_device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
            logger.info(f"Pre-loading ChatterboxTurboTTS model weights on device '{actual_device}'...")
            from chatterbox.tts_turbo import ChatterboxTurboTTS
            cls._shared_model = ChatterboxTurboTTS.from_pretrained(device=actual_device)
            logger.info("ChatterboxTurboTTS pre-loaded successfully.")
        return cls._shared_model

    def _get_model(self):
        if ChatterboxTurboTTSService._shared_model is None:
            ChatterboxTurboTTSService.preload(self.device)

        self._model = ChatterboxTurboTTSService._shared_model
        if hasattr(self._model, "sr") and self._model.sr:
            self._sample_rate = self._model.sr
        return self._model

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[TTSAudioRawFrame, None]:
        text_clean = text.strip()
        if not text_clean or not any(c.isalnum() for c in text_clean):
            return

        logger.info(f"Generating Chatterbox Turbo speech for text: '{text_clean[:60]}...'")
        model = self._get_model()

        def _generate():
            kwargs = {}
            if self.audio_prompt_path and self.audio_prompt_path.strip():
                kwargs["audio_prompt_path"] = self.audio_prompt_path.strip()
            with torch.inference_mode():
                return model.generate(text_clean, **kwargs)

        loop = asyncio.get_running_loop()
        wav = await loop.run_in_executor(None, _generate)

        if wav is None or wav.numel() == 0:
            return

        # Convert float32 [-1.0, 1.0] tensor to 16-bit PCM bytes
        wav_pcm = (wav * 32767.0).clamp(-32768.0, 32767.0).to(torch.int16).cpu().numpy()
        pcm_bytes = wav_pcm.tobytes()

        # Stream audio in 20ms micro-chunks (480 samples @ 24kHz 16-bit PCM = 960 bytes)
        chunk_size = 960
        for i in range(0, len(pcm_bytes), chunk_size):
            chunk = pcm_bytes[i : i + chunk_size]
            yield TTSAudioRawFrame(
                audio=chunk,
                sample_rate=self.sample_rate,
                num_channels=1
            )


class EdgeTTSService(TTSService):
    """
    Real-time EdgeTTS Service inheriting Pipecat's TTSService.
    Uses sentence-level text aggregation for smooth natural speech synthesis.
    """
    Settings = TTSSettings

    def __init__(
        self,
        voice: Optional[str] = None,
        sample_rate: int = 24000,
        model_name: Optional[str] = None,
        **kwargs
    ):
        voice = voice or settings.EDGE_VOICE
        model_name = model_name or settings.EDGE_MODEL
        super().__init__(
            sample_rate=sample_rate,
            settings=TTSSettings(model=model_name, voice=voice, language=None),
            **kwargs
        )
        self.voice = voice

    async def run_tts(self, text: str, context_id: str):
        text_clean = text.strip()
        if text_clean and any(c.isalnum() for c in text_clean):
            logger.info(f"Generating EdgeTTS speech for text: '{text_clean[:60]}...'")
            communicate = edge_tts.Communicate(text_clean, self.voice)
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    yield TTSAudioRawFrame(
                        audio=chunk["data"],
                        sample_rate=self.sample_rate,
                        num_channels=1
                    )


class KokoroTTSService(TTSService):
    """
    Real-time high-speed local Kokoro-82M TTS Service inheriting Pipecat's TTSService.
    Ultra-lightweight (82M params), sub-100ms TTFB local streaming speech synthesis.
    """
    Settings = TTSSettings
    _shared_pipeline = None

    def __init__(
        self,
        voice: Optional[str] = None,
        lang_code: Optional[str] = None,
        device: Optional[str] = None,
        sample_rate: int = 24000,
        model_name: Optional[str] = None,
        **kwargs
    ):
        voice = voice or settings.KOKORO_VOICE
        lang_code = lang_code or settings.KOKORO_LANG_CODE
        device = device or settings.CHATTERBOX_DEVICE
        model_name = model_name or settings.KOKORO_MODEL
        super().__init__(
            sample_rate=sample_rate,
            settings=TTSSettings(model=model_name, voice=voice, language=lang_code),
            **kwargs
        )
        self._sample_rate = sample_rate
        self.voice = voice
        self.lang_code = lang_code
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"

    @classmethod
    def preload(
        cls,
        lang_code: Optional[str] = None,
        device: Optional[str] = None,
        voice: Optional[str] = None,
        **kwargs
    ):
        """Pre-load Kokoro KPipeline weights into CUDA/CPU memory at server startup."""
        lang_code = lang_code or settings.KOKORO_LANG_CODE
        device = device or settings.CHATTERBOX_DEVICE
        if cls._shared_pipeline is None:
            actual_device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
            logger.info(f"Pre-loading Kokoro-82M KPipeline on device '{actual_device}'...")
            from kokoro import KPipeline
            cls._shared_pipeline = KPipeline(lang_code=lang_code, device=actual_device)
            logger.info("Kokoro-82M pre-loaded successfully.")
        return cls._shared_pipeline

    def _get_pipeline(self):
        if KokoroTTSService._shared_pipeline is None:
            KokoroTTSService.preload(self.lang_code, self.device)
        return KokoroTTSService._shared_pipeline

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[TTSAudioRawFrame, None]:
        text_clean = text.strip()
        if not text_clean or not any(c.isalnum() for c in text_clean):
            return

        logger.info(f"Generating Kokoro-82M speech for text: '{text_clean[:60]}...'")
        pipeline = self._get_pipeline()

        def _generate_chunks():
            with torch.inference_mode():
                # Kokoro pipeline yields (gs, ps, audio_tensor) per phrase chunk
                return list(pipeline(text_clean, voice=self.voice))

        loop = asyncio.get_running_loop()
        chunks = await loop.run_in_executor(None, _generate_chunks)

        for chunk_idx, (gs, ps, audio) in enumerate(chunks):
            if audio is None:
                continue

            # Convert float32 [-1.0, 1.0] tensor to 16-bit PCM bytes
            audio_tensor = audio.detach().cpu() if isinstance(audio, torch.Tensor) else torch.from_numpy(audio)
            if audio_tensor.numel() == 0:
                continue

            wav_pcm = (audio_tensor * 32767.0).clamp(-32768.0, 32767.0).to(torch.int16).numpy()
            pcm_bytes = wav_pcm.tobytes()

            # Stream audio in 20ms micro-chunks (480 samples @ 24kHz 16-bit PCM = 960 bytes)
            chunk_size = 960
            for i in range(0, len(pcm_bytes), chunk_size):
                chunk = pcm_bytes[i : i + chunk_size]
                yield TTSAudioRawFrame(
                    audio=chunk,
                    sample_rate=self._sample_rate,
                    num_channels=1
                )
