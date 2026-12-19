import unittest
from src.config.settings import Settings

class TestPipelineArchitecture(unittest.TestCase):
    def test_settings_stt_properties(self):
        s1 = Settings()
        s1.STT_PROVIDER = "parakeet"
        self.assertTrue(s1.use_parakeet)
        self.assertFalse(s1.use_whisper)

        s2 = Settings()
        s2.STT_PROVIDER = "whisper_local"
        self.assertTrue(s2.use_whisper)
        self.assertFalse(s2.use_parakeet)

    def test_settings_tts_properties(self):
        s1 = Settings()
        s1.TTS_PROVIDER = "chatterbox"
        self.assertTrue(s1.use_chatterbox)
        self.assertFalse(s1.use_kokoro)
        self.assertFalse(s1.use_edge)

        s2 = Settings()
        s2.TTS_PROVIDER = "kokoro"
        self.assertTrue(s2.use_kokoro)

        s3 = Settings()
        s3.TTS_PROVIDER = "edge"
        self.assertTrue(s3.use_edge)

if __name__ == "__main__":
    unittest.main()

