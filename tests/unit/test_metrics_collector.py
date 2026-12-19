import unittest
import time
from src.core.metrics_collector import LatencyMetricsCollector, TurnMetrics


class TestLatencyMetricsCollector(unittest.IsolatedAsyncioTestCase):
    def test_turn_metrics_creation_and_to_dict(self):
        """Verify TurnMetrics JSON dictionary structure for WebSocket frontend streaming."""
        turn = TurnMetrics(
            turn_id=1,
            vad_stop_delay_ms=320.0,
            stt_provider="nvidia",
            stt_model="parakeet-tdt-0.6b-v3",
            stt_audio_duration_ms=2400.0,
            stt_turnaround_ms=215.0,
            stt_inference_ms=180.0,
            stt_rtf=0.0896,
            llm_provider="anthropic",
            llm_model="claude-3-5-sonnet-20241022",
            llm_ttft_ms=720.0,
            llm_generation_ms=1100.0,
            tts_provider="kokoro",
            tts_model="kokoro-82m",
            tts_ttfa_ms=145.0,
            tts_generation_ms=620.0,
            e2e_latency_ms=1080.0,
            interrupted=False,
        )

        d = turn.to_dict()
        self.assertEqual(d["type"], "metrics_update")
        self.assertEqual(d["data"]["turn_id"], 1)
        self.assertNotIn("user_text", d["data"])
        self.assertNotIn("llm_context", d["data"])
        self.assertEqual(d["data"]["vad"]["stop_delay_ms"], 320.0)
        self.assertEqual(d["data"]["stt"]["turnaround_ms"], 215.0)
        self.assertEqual(d["data"]["stt"]["rtf"], 0.0896)
        self.assertEqual(d["data"]["llm"]["ttft_ms"], 720.0)
        self.assertEqual(d["data"]["tts"]["ttfa_ms"], 145.0)
        self.assertEqual(d["data"]["e2e_latency_ms"], 1080.0)

    def test_collector_percentile_calculations(self):
        """Verify p50, p95, p99 percentile mathematics."""
        collector = LatencyMetricsCollector()
        values = [100.0, 200.0, 300.0, 400.0, 500.0]

        p50 = collector._calc_percentile(values, 50)
        p95 = collector._calc_percentile(values, 95)
        p99 = collector._calc_percentile(values, 99)

        self.assertEqual(p50, 300.0)
        self.assertTrue(p95 > 400.0)
        self.assertTrue(p99 > p95)

    def test_full_turn_lifecycle_recording(self):
        """Verify metric timestamps record correctly across turn lifecycle."""
        collector = LatencyMetricsCollector()
        t = collector.start_new_turn(vad_stop_delay_ms=300.0)
        self.assertEqual(t.turn_id, 1)

        time.sleep(0.01)
        collector.record_stt(
            provider="nvidia",
            model="parakeet-tdt-0.6b-v3",
            audio_duration_ms=1000.0,
            inference_ms=10.0,
        )
        self.assertTrue(t.stt_turnaround_ms > 0)
        self.assertTrue(t.stt_rtf > 0)

        time.sleep(0.01)
        collector.record_llm_first_token(provider="anthropic", model="claude-3-5-sonnet")
        self.assertTrue(t.llm_ttft_ms > 0)

        time.sleep(0.01)
        collector.record_tts_first_audio(provider="kokoro", model="kokoro-82m")
        self.assertTrue(t.tts_ttfa_ms > 0)

        time.sleep(0.01)
        completed = collector.record_first_audio_sent()
        self.assertIsNotNone(completed)
        self.assertTrue(completed.e2e_latency_ms > 0)
        self.assertEqual(len(collector.turns), 1)

    async def test_latency_monitor_processor_frame_handling(self):
        """Verify LatencyMonitorProcessor correctly processes VAD stop followed by STT TranscriptionFrame."""
        from pipecat.frames.frames import VADUserStoppedSpeakingFrame, TranscriptionFrame, TextFrame, TTSAudioRawFrame
        from pipecat.processors.frame_processor import FrameDirection
        from src.processors.latency_monitor import LatencyMonitorProcessor

        collector = LatencyMetricsCollector()
        monitor = LatencyMonitorProcessor(collector=collector)

        # 1. VADUserStoppedSpeakingFrame arrives
        await monitor.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        self.assertIsNotNone(collector.current_turn)
        self.assertEqual(collector.current_turn.turn_id, 1)

        # 2. TranscriptionFrame arrives
        tf = TranscriptionFrame(text="Hello world", user_id="user", timestamp="2026-08-20T19:00:00")
        tf.audio_duration_ms = 1000.0
        tf.stt_turnaround_ms = 150.0
        tf.stt_inference_ms = 120.0
        await monitor.process_frame(tf, FrameDirection.DOWNSTREAM)

        self.assertEqual(collector.current_turn.stt_turnaround_ms, 150.0)
        self.assertEqual(collector.current_turn.stt_inference_ms, 120.0)

        # 3. LLM TextFrame arrives
        await monitor.process_frame(TextFrame(text="Hello!"), FrameDirection.DOWNSTREAM)
        self.assertTrue(collector.current_turn.llm_ttft_ms >= 0)

        # 4. TTS audio arrives
        await monitor.process_frame(TTSAudioRawFrame(audio=b"1234", sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)
        self.assertEqual(len(collector.turns), 1)
        self.assertEqual(collector.turns[0].stt_turnaround_ms, 150.0)

    async def test_dual_latency_monitors_pipeline_flow(self):
        """Verify stt_latency_monitor and output_latency_monitor work together without wiping STT metrics."""
        from pipecat.frames.frames import VADUserStoppedSpeakingFrame, TranscriptionFrame, TextFrame, TTSAudioRawFrame
        from pipecat.processors.frame_processor import FrameDirection
        from src.processors.latency_monitor import LatencyMonitorProcessor

        collector = LatencyMetricsCollector()
        stt_monitor = LatencyMonitorProcessor(collector=collector)
        output_monitor = LatencyMonitorProcessor(collector=collector)

        # 1. VAD stop arrives at stt_monitor
        await stt_monitor.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        self.assertIsNotNone(collector.current_turn)

        # 2. TranscriptionFrame arrives at stt_monitor
        tf = TranscriptionFrame(text="Test user prompt", user_id="user", timestamp="2026-08-20T19:00:00")
        tf.audio_duration_ms = 1200.0
        tf.stt_turnaround_ms = 180.0
        tf.stt_inference_ms = 150.0
        await stt_monitor.process_frame(tf, FrameDirection.DOWNSTREAM)

        # Verify STT data was saved on current turn
        self.assertEqual(collector.current_turn.stt_turnaround_ms, 180.0)

        # 3. VAD stop flows down to output_monitor (should NOT reset turn or clear STT data!)
        await output_monitor.process_frame(VADUserStoppedSpeakingFrame(), FrameDirection.DOWNSTREAM)
        self.assertEqual(collector.current_turn.stt_turnaround_ms, 180.0)

        # 4. LLM TextFrame arrives at output_monitor
        await output_monitor.process_frame(TextFrame(text="Response"), FrameDirection.DOWNSTREAM)

        # 5. TTS audio arrives at output_monitor
        await output_monitor.process_frame(TTSAudioRawFrame(audio=b"abcd", sample_rate=16000, num_channels=1), FrameDirection.DOWNSTREAM)

        # Verify turn completed with non-zero STT turnaround
        self.assertEqual(len(collector.turns), 1)
        self.assertEqual(collector.turns[0].stt_turnaround_ms, 180.0)
        self.assertEqual(collector.turns[0].stt_inference_ms, 150.0)


if __name__ == "__main__":
    unittest.main()
