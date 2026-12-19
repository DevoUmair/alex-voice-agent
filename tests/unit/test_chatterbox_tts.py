import unittest
from unittest.mock import MagicMock, patch
import torch
from src.config.settings import Settings
from src.services.tts_service import ChatterboxTurboTTSService

class TestChatterboxTTS(unittest.TestCase):
    def test_chatterbox_settings_property(self):
        s = Settings()
        s.TTS_PROVIDER = "chatterbox"
        self.assertTrue(s.use_chatterbox)

        s2 = Settings()
        s2.TTS_PROVIDER = "edge"
        self.assertFalse(s2.use_chatterbox)

    def test_chatterbox_service_instantiation(self):
        service = ChatterboxTurboTTSService(device="cpu", audio_prompt_path=None)
        self.assertEqual(service.device, "cpu")
        self.assertIsNone(service.audio_prompt_path)
        self.assertEqual(service.sample_rate, 24000)

    @patch("chatterbox.tts_turbo.ChatterboxTurboTTS.from_pretrained")
    def test_chatterbox_service_run_tts_mocked(self, mock_from_pretrained):
        mock_model = MagicMock()
        mock_model.sr = 24000
        # Mock generate returning 1 second of float tensor audio at 24kHz
        mock_model.generate.return_value = torch.zeros((1, 24000), dtype=torch.float32)
        mock_from_pretrained.return_value = mock_model

        service = ChatterboxTurboTTSService(device="cpu")
        
        # Test run_tts generator
        import asyncio
        async def run_test():
            frames = []
            async for frame in service.run_tts("Hello world", "ctx_1"):
                frames.append(frame)
            return frames

        frames = asyncio.run(run_test())
        self.assertGreater(len(frames), 0)
        self.assertEqual(frames[0].sample_rate, 24000)

if __name__ == "__main__":
    unittest.main()
