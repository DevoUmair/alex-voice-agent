import unittest
from pipecat.audio.filters.rnnoise_filter import RNNoiseFilter
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams

class TestAudioFilterAndVAD(unittest.TestCase):
    def test_rnnoise_filter_instantiation(self):
        """Verify RNNoiseFilter can be instantiated properly."""
        filter_instance = RNNoiseFilter()
        self.assertIsNotNone(filter_instance)
        self.assertIsInstance(filter_instance, RNNoiseFilter)

    def test_fastapi_websocket_params_audio_filter(self):
        """Verify FastAPIWebsocketParams accepts audio_in_filter=RNNoiseFilter()."""
        filter_instance = RNNoiseFilter()
        params = FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_in_filter=filter_instance,
            audio_out_enabled=True,
        )
        self.assertEqual(params.audio_in_filter, filter_instance)

    def test_tuned_vad_params(self):
        """Verify tuned VADParams values for noise suppression and interruption prevention."""
        vad_params = VADParams(confidence=0.80, start_secs=0.55, stop_secs=0.4, min_volume=0.55)
        self.assertEqual(vad_params.confidence, 0.80)
        self.assertEqual(vad_params.start_secs, 0.55)
        self.assertEqual(vad_params.min_volume, 0.55)

if __name__ == "__main__":
    unittest.main()
