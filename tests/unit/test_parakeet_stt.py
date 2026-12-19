import unittest
import sys
import os
from unittest.mock import MagicMock, AsyncMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from pipecat.frames.frames import StartFrame, VADUserStartedSpeakingFrame, VADUserStoppedSpeakingFrame, InputAudioRawFrame, TranscriptionFrame
from src.services.parakeet_stt import ParakeetSTTService

class TestParakeetSTTService(unittest.IsolatedAsyncioTestCase):
    @patch("src.services.parakeet_stt.ParakeetSTTService.preload")
    async def test_parakeet_stt_transcription(self, mock_preload):
        mock_model = MagicMock()
        mock_result = MagicMock()
        mock_result.text = "My name is John Smith and my date of birth is 1985-03-12."
        mock_model.transcribe.return_value = [mock_result]
        mock_preload.return_value = mock_model

        stt = ParakeetSTTService(model_name="nvidia/parakeet-tdt-0.6b-v3", device="cuda")
        stt.push_frame = AsyncMock()
        stt._task_manager = MagicMock()
        stt.create_task = MagicMock()
        stt._handle_transcription = AsyncMock()

        # Send StartFrame to initialize lifecycle state
        await stt.process_frame(StartFrame(), MagicMock())

        # Simulate VAD user speaking sequence
        start_frame = VADUserStartedSpeakingFrame()
        await stt.process_frame(start_frame, MagicMock())

        self.assertTrue(stt._user_speaking)

        # Feed 3.2 seconds of sample audio bytes
        sample_pcm = b"\x00\x00" * 25600
        audio_frame = InputAudioRawFrame(audio=sample_pcm, sample_rate=16000, num_channels=1)
        await stt.process_frame(audio_frame, MagicMock())

        stop_frame = VADUserStoppedSpeakingFrame()
        await stt.process_frame(stop_frame, MagicMock())

        self.assertFalse(stt._user_speaking)

        # Verify transcription frame pushed downstream
        pushed_frames = [call[0][0] for call in stt.push_frame.call_args_list]
        transcription_frames = [f for f in pushed_frames if isinstance(f, TranscriptionFrame)]
        
        self.assertTrue(len(transcription_frames) > 0)
        self.assertEqual(transcription_frames[0].text, "My name is John Smith and my date of birth is 1985-03-12.")

if __name__ == "__main__":
    unittest.main()
