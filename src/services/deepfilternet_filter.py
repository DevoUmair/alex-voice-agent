import numpy as np
import torch
from loguru import logger

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.audio.resamplers.base_audio_resampler import SoxrQuality
from pipecat.frames.frames import FilterControlFrame, FilterEnableFrame

try:
    from df.enhance import enhance, init_df
    from df.modules import get_device
except ImportError as e:
    init_df = None
    enhance = None
    get_device = None
    logger.error(f"DeepFilterNet not installed: {e}")


class DeepFilterNetFilter(BaseAudioFilter):
    """Audio filter using DeepFilterNet for real-time neural noise suppression."""

    def __init__(
        self,
        post_filter: bool = False,
        atten_lim_db: float | None = None,
        model_name: str = "DeepFilterNet3",
        resampler_quality: SoxrQuality = "QQ",
        device: str | None = None,
    ) -> None:
        super().__init__()
        self._filtering = True
        self._sample_rate = 0
        self._model = None
        self._df_state = None
        self._df_ready = False
        self._post_filter = post_filter
        self._atten_lim_db = atten_lim_db
        self._model_name = model_name
        self._resampler_quality: SoxrQuality = resampler_quality
        self._resampler_in = None
        self._resampler_out = None
        self._buffer = bytearray()
        self._device_override = device
        self._device = None

    async def start(self, sample_rate: int):
        self._sample_rate = sample_rate

        if init_df is None:
            logger.error("DeepFilterNet is not installed. DeepFilterNet filter disabled.")
            self._df_ready = False
            return

        try:
            logger.info(f"Initializing {self._model_name}...")
            self._model, self._df_state, _ = init_df(
                model_base_dir=self._model_name,
                post_filter=self._post_filter,
                log_file=None,
                log_level="WARNING",
            )
            if self._device_override:
                self._device = torch.device(self._device_override)
                try:
                    from df.config import config
                    config.set("DEVICE", str(self._device_override), str, "train")
                except Exception:
                    pass
            else:
                self._device = get_device() if get_device else torch.device("cpu")

            self._model = self._model.to(self._device)
            self._model.eval()
            self._df_ready = True
            logger.info(f"{self._model_name} initialized successfully on device {self._device}.")
        except Exception as e:
            logger.error(f"Failed to initialize DeepFilterNet: {e}")
            self._df_ready = False
            return

        if self._sample_rate != 48000:
            logger.info(f"DeepFilterNet filter enabling resampling: {self._sample_rate} <-> 48000")
            try:
                from pipecat.audio.resamplers.soxr_stream_resampler import SOXRStreamAudioResampler

                self._resampler_in = SOXRStreamAudioResampler(quality=self._resampler_quality)
                self._resampler_out = SOXRStreamAudioResampler(quality=self._resampler_quality)
            except ImportError as e:
                logger.error(f"Could not import SOXRStreamAudioResampler for resampling: {e}")
                self._df_ready = False

    async def stop(self):
        self._model = None
        self._df_state = None
        self._df_ready = False
        self._resampler_in = None
        self._resampler_out = None
        self._buffer = bytearray()

    async def process_frame(self, frame: FilterControlFrame):
        if isinstance(frame, FilterEnableFrame):
            self._filtering = frame.enable

    async def filter(self, audio: bytes) -> bytes:
        if not self._df_ready or not self._filtering or self._model is None:
            return audio

        if len(audio) == 0:
            return b""

        try:
            # DeepFilterNet requires 48kHz audio stream
            in_audio = audio
            if self._sample_rate != 48000 and self._resampler_in:
                in_audio = await self._resampler_in.resample(audio, self._sample_rate, 48000)

            if len(in_audio) == 0:
                return b""

            self._buffer.extend(in_audio)

            # DeepFilterNet hop size (typically 480 samples @ 48kHz = 960 bytes for int16 PCM)
            hop_size = self._df_state.hop_size() if hasattr(self._df_state, "hop_size") else 480
            frame_bytes = hop_size * 2  # 16-bit PCM mono

            num_bytes_to_process = (len(self._buffer) // frame_bytes) * frame_bytes
            if num_bytes_to_process == 0:
                return b""

            chunk_bytes = bytes(self._buffer[:num_bytes_to_process])
            del self._buffer[:num_bytes_to_process]

            audio_samples = np.frombuffer(chunk_bytes, dtype=np.int16).copy()
            audio_tensor = torch.from_numpy(audio_samples).float().unsqueeze(0) / 32768.0

            with torch.no_grad():
                enhanced_tensor = enhance(
                    self._model,
                    self._df_state,
                    audio_tensor,
                    pad=False,
                    atten_lim_db=self._atten_lim_db,
                )

            enhanced_np = enhanced_tensor.squeeze(0).cpu().numpy()
            enhanced_int16 = np.clip(enhanced_np * 32767.0, -32768, 32767).astype(np.int16)
            filtered_bytes = enhanced_int16.tobytes()

            if self._sample_rate != 48000 and self._resampler_out:
                return await self._resampler_out.resample(filtered_bytes, 48000, self._sample_rate)

            return filtered_bytes
        except Exception as e:
            logger.error(f"DeepFilterNet processing error: {e}")
            return audio
