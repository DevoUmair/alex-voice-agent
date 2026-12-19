import unittest
import sys
import os
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.services.tts_service import KokoroTTSService
from pipecat.services.tts_service import TTSAudioRawFrame

class TestKokoroTTSService(unittest.IsolatedAsyncioTestCase):
    @patch("kokoro.KPipeline")
    async def test_kokoro_tts_generation(self, mock_kpipeline_cls):
        import torch
        import numpy as np

        # Mock KPipeline instance
        mock_pipeline = MagicMock()
        mock_audio = torch.zeros(24000, dtype=torch.float32)
        mock_pipeline.return_value = [("Hello", "həloʊ", mock_audio)]
        mock_kpipeline_cls.return_value = mock_pipeline

        service = KokoroTTSService(voice="af_heart", device="cpu")
        frames = []
        async for frame in service.run_tts("Hello, world!", context_id="ctx_1"):
            frames.append(frame)

        self.assertGreater(len(frames), 0)
        self.assertIsInstance(frames[0], TTSAudioRawFrame)
        self.assertEqual(frames[0].sample_rate, 24000)

if __name__ == "__main__":
    unittest.main()
