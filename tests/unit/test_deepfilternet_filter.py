import unittest
import asyncio
import numpy as np

from pipecat.audio.filters.base_audio_filter import BaseAudioFilter
from pipecat.frames.frames import FilterEnableFrame
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

from src.services.deepfilternet_filter import DeepFilterNetFilter


class TestDeepFilterNetFilter(unittest.TestCase):
    def setUp(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)

    def tearDown(self):
        self.loop.close()

    def test_instantiation(self):
        """Verify DeepFilterNetFilter can be instantiated with default and custom parameters."""
        filter_instance = DeepFilterNetFilter()
        self.assertIsNotNone(filter_instance)
        self.assertIsInstance(filter_instance, BaseAudioFilter)
        self.assertTrue(filter_instance._filtering)

        custom_filter = DeepFilterNetFilter(post_filter=True, atten_lim_db=12.0)
        self.assertTrue(custom_filter._post_filter)
        self.assertEqual(custom_filter._atten_lim_db, 12.0)

    def test_fastapi_websocket_params(self):
        """Verify FastAPIWebsocketParams accepts DeepFilterNetFilter."""
        filter_instance = DeepFilterNetFilter()
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_filter=filter_instance,
            audio_out_enabled=True,
        )
        self.assertEqual(params.audio_in_filter, filter_instance)

    def test_lifecycle_and_filtering_16khz(self):
        """Test DeepFilterNetFilter start, filter, and stop at 16kHz sample rate."""
        filter_instance = DeepFilterNetFilter()

        # Start filter at 16kHz
        self.loop.run_until_complete(filter_instance.start(16000))
        self.assertEqual(filter_instance._sample_rate, 16000)

        # Generate 100ms of 16kHz PCM int16 audio (1600 samples = 3200 bytes)
        t = np.linspace(0, 0.1, 1600, endpoint=False)
        audio_samples = (0.3 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
        raw_pcm = audio_samples.tobytes()

        # Filter audio
        filtered_pcm = self.loop.run_until_complete(filter_instance.filter(raw_pcm))
        self.assertIsInstance(filtered_pcm, bytes)

        # Stop filter
        self.loop.run_until_complete(filter_instance.stop())
        self.assertFalse(filter_instance._df_ready)

    def test_empty_audio_handling(self):
        """Verify empty audio returns empty bytes without processing errors."""
        filter_instance = DeepFilterNetFilter()
        self.loop.run_until_complete(filter_instance.start(16000))

        result = self.loop.run_until_complete(filter_instance.filter(b""))
        self.assertEqual(result, b"")

        self.loop.run_until_complete(filter_instance.stop())

    def test_control_frame_disable(self):
        """Verify FilterEnableFrame can disable and enable filtering."""
        filter_instance = DeepFilterNetFilter()
        self.loop.run_until_complete(filter_instance.start(16000))

        # Disable filtering
        disable_frame = FilterEnableFrame(enable=False)
        self.loop.run_until_complete(filter_instance.process_frame(disable_frame))
        self.assertFalse(filter_instance._filtering)

        raw_pcm = b"\x00\x00" * 320
        result = self.loop.run_until_complete(filter_instance.filter(raw_pcm))
        # When disabled, should return original audio untouched
        self.assertEqual(result, raw_pcm)

        # Re-enable filtering
        enable_frame = FilterEnableFrame(enable=True)
        self.loop.run_until_complete(filter_instance.process_frame(enable_frame))
        self.assertTrue(filter_instance._filtering)

        self.loop.run_until_complete(filter_instance.stop())


if __name__ == "__main__":
    unittest.main()
