import math
import time
import logging
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

logger = logging.getLogger(__name__)


@dataclass
class TurnMetrics:
    """Class representing a single voice conversation turn's latency metrics and context."""
    turn_id: int
    t0_vad_stop: float = 0.0          # VAD user stopped speaking timestamp (sec)
    t1_stt_final: float = 0.0          # STT final transcription frame timestamp (sec)
    t2_llm_first_token: float = 0.0    # LLM 1st output token timestamp (sec)
    t3_tts_first_audio: float = 0.0    # TTS 1st audio frame synthesized timestamp (sec)
    t4_first_audio_sent: float = 0.0   # Transport 1st audio frame sent timestamp (sec)

    vad_stop_delay_ms: float = 300.0   # VAD stop window delay in ms (default 300ms)
    
    stt_provider: str = "parakeet"
    stt_model: str = "nvidia/parakeet-tdt-0.6b-v3"
    stt_audio_duration_ms: float = 0.0
    stt_turnaround_ms: float = 0.0
    stt_inference_ms: float = 0.0
    stt_rtf: float = 0.0

    user_text: str = ""
    assistant_text: str = ""
    llm_context_snapshot: List[Dict[str, Any]] = field(default_factory=list)

    llm_provider: str = "anthropic"
    llm_model: str = "claude-3-5-sonnet-20241022"
    llm_ttft_ms: float = 0.0
    llm_generation_ms: float = 0.0

    tts_provider: str = "chatterbox"
    tts_model: str = "chatterbox-turbo-350m"
    tts_ttfa_ms: float = 0.0
    tts_generation_ms: float = 0.0

    e2e_latency_ms: float = 0.0
    interrupted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert TurnMetrics into JSON serializable dictionary for WebSocket frontend streaming."""
        return {
            "type": "metrics_update",
            "data": {
                "turn_id": self.turn_id,
                "vad": {
                    "stop_delay_ms": round(self.vad_stop_delay_ms, 1)
                },
                "stt": {
                    "provider": self.stt_provider,
                    "model": self.stt_model,
                    "audio_duration_ms": round(self.stt_audio_duration_ms, 1),
                    "turnaround_ms": round(self.stt_turnaround_ms, 1),
                    "inference_ms": round(self.stt_inference_ms, 1),
                    "rtf": round(self.stt_rtf, 4)
                },
                "llm": {
                    "provider": self.llm_provider,
                    "model": self.llm_model,
                    "ttft_ms": round(self.llm_ttft_ms, 1),
                    "generation_ms": round(self.llm_generation_ms, 1)
                },
                "tts": {
                    "provider": self.tts_provider,
                    "model": self.tts_model,
                    "ttfa_ms": round(self.tts_ttfa_ms, 1),
                    "generation_ms": round(self.tts_generation_ms, 1)
                },
                "e2e_latency_ms": round(self.e2e_latency_ms, 1),
                "interrupted": self.interrupted
            }
        }


class LatencyMetricsCollector:
    """
    Collector and statistics aggregator for Voice Agent real-time latency metrics.
    Tracks nanosecond timestamps across VAD, STT, LLM, TTS, and Transport stages.
    """

    def __init__(self):
        self.turns: List[TurnMetrics] = []
        self.current_turn: Optional[TurnMetrics] = None
        self.turn_counter: int = 0
        self.interruption_count: int = 0
        self.tool_calls_recorded: List[Dict[str, Any]] = []

    def record_tool_execution(self, tool_name: str, args: Dict[str, Any], result: Dict[str, Any], is_success: bool):
        """Record tool call execution directly from PipecatToolSuite."""
        self.tool_calls_recorded.append({
            "tool_name": tool_name,
            "args": args,
            "result": result,
            "is_success": is_success
        })
        logger.info(f"Recorded tool execution metric: tool='{tool_name}', success={is_success}")

    def start_new_turn(self, vad_stop_delay_ms: float = 300.0) -> TurnMetrics:
        """Initialize a new turn metric state."""
        self.turn_counter += 1
        turn = TurnMetrics(
            turn_id=self.turn_counter,
            vad_stop_delay_ms=vad_stop_delay_ms,
            t0_vad_stop=time.perf_counter()
        )
        self.current_turn = turn
        return turn

    def record_stt(
        self,
        provider: str,
        model: str,
        audio_duration_ms: float,
        turnaround_ms: float = 0.0,
        inference_ms: float = 0.0,
        user_text: str = "",
    ):
        """Record STT completion timestamp t1 and compute turnaround and RTF."""
        if not self.current_turn:
            return
        t = self.current_turn
        t.t1_stt_final = time.perf_counter()
        t.stt_provider = provider
        t.stt_model = model
        t.stt_audio_duration_ms = audio_duration_ms
        if user_text:
            t.user_text = user_text
        
        calc_turnaround = max(0.1, (t.t1_stt_final - t.t0_vad_stop) * 1000.0)
        t.stt_turnaround_ms = turnaround_ms if turnaround_ms > 0 else calc_turnaround
        t.stt_inference_ms = inference_ms if inference_ms > 0 else calc_turnaround

        if audio_duration_ms > 0:
            t.stt_rtf = t.stt_turnaround_ms / audio_duration_ms
        else:
            t.stt_rtf = 0.0

    def record_llm_context(self, context_messages: List[Dict[str, Any]]):
        """Record current LLM context messages being passed into the LLM on this turn."""
        if not self.current_turn:
            return
        clean_msgs = []
        for m in context_messages:
            if isinstance(m, dict):
                role = m.get("role", "unknown")
                content = m.get("content", "")
                if isinstance(content, list):
                    content = json.dumps(content)
                clean_msgs.append({"role": role, "content": str(content)})
        self.current_turn.llm_context_snapshot = clean_msgs

    def record_llm_first_token(self, provider: str, model: str):
        """Record LLM token output, TTFT on first token, and update total LLM generation duration."""
        if not self.current_turn:
            return
        t = self.current_turn
        now = time.perf_counter()
        if t.t2_llm_first_token == 0.0:
            t.t2_llm_first_token = now
            t.llm_provider = provider
            t.llm_model = model
            start = t.t1_stt_final if t.t1_stt_final > 0 else t.t0_vad_stop
            t.llm_ttft_ms = max(0.0, (t.t2_llm_first_token - start) * 1000.0)
        else:
            t.llm_generation_ms = max(0.0, (now - t.t2_llm_first_token) * 1000.0)

    # Alias for API compatibility
    record_llm_token = record_llm_first_token

    def record_tts_first_audio(self, provider: str, model: str):
        """Record TTS audio frame output, TTFA on first frame, and update total TTS generation duration."""
        if not self.current_turn:
            return
        t = self.current_turn
        now = time.perf_counter()
        if t.t3_tts_first_audio == 0.0:
            t.t3_tts_first_audio = now
            t.tts_provider = provider
            t.tts_model = model
            start = t.t2_llm_first_token if t.t2_llm_first_token > 0 else t.t1_stt_final
            t.tts_ttfa_ms = max(0.0, (t.t3_tts_first_audio - start) * 1000.0)
        else:
            t.tts_generation_ms = max(0.0, (now - t.t3_tts_first_audio) * 1000.0)

    # Alias for API compatibility
    record_tts_audio_frame = record_tts_first_audio

    def record_first_audio_sent(self) -> Optional[TurnMetrics]:
        """Record transport first audio sent timestamp t4, finalize E2E latency, and archive turn."""
        if not self.current_turn or self.current_turn.t4_first_audio_sent > 0:
            return None

        t = self.current_turn
        t.t4_first_audio_sent = time.perf_counter()
        
        # Calculate E2E Speech-to-Speech latency independently: t4 - t0
        t.e2e_latency_ms = max(0.0, (t.t4_first_audio_sent - t.t0_vad_stop) * 1000.0)
        
        self.turns.append(t)
        self.print_turn_summary(t)
        return t

    def mark_interrupted(self):
        """Mark active bot speaking as interrupted by user (barge-in)."""
        self.interruption_count += 1
        if self.current_turn:
            self.current_turn.interrupted = True

    def _calc_percentile(self, values: List[float], p: float) -> float:
        """Calculate p50, p95, p99 percentile from array of floats."""
        if not values:
            return 0.0
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return sorted_vals[int(k)]
        d0 = sorted_vals[int(f)] * (c - k)
        d1 = sorted_vals[int(c)] * (k - f)
        return d0 + d1

    def print_turn_summary(self, t: TurnMetrics):
        """Print clean, human-readable turn latency and full context summary to server terminal."""
        user_txt = t.user_text if t.user_text else "(Transcribing...)"
        assistant_txt = t.assistant_text if t.assistant_text else "(No output recorded)"
        context_str = json.dumps(t.llm_context_snapshot, indent=2) if t.llm_context_snapshot else "[]"

        msg = (
            f"\n======================= [TURN {t.turn_id} LATENCY & CONTEXT SUMMARY] =======================\n"
            f"🗣️  STT TRANSCRIBED TEXT  : \"{user_txt}\"\n"
            f"🤖  ASSISTANT RESPONSE    : \"{assistant_txt}\"\n"
            f"🧠 CURRENT LLM CONTEXT   : {len(t.llm_context_snapshot)} messages in conversation history\n"
            f"--------------------------------------------------------------------------------\n"
            f"VAD  Stop Delay            : {t.vad_stop_delay_ms:.1f} ms\n"
            f"STT  {t.stt_model:<21s} : {t.stt_turnaround_ms:.1f} ms (Inference: {t.stt_inference_ms:.1f}ms | Audio: {t.stt_audio_duration_ms/1000.0:.2f}s | RTF: {t.stt_rtf:.3f})\n"
            f"LLM  {t.llm_model:<21s} : {t.llm_ttft_ms:.1f} ms TTFT\n"
            f"TTS  {t.tts_model:<21s} : {t.tts_ttfa_ms:.1f} ms TTFA\n"
            f"--------------------------------------------------------------------------------\n"
            f"E2E Response Latency (t4-t0): {t.e2e_latency_ms:.1f} ms [Interrupted: {'Yes' if t.interrupted else 'No'}]\n"
            f"================================================================================\n"
        )
        try:
            print(msg, flush=True)
        except Exception:
            pass

    def print_session_summary(self):
        """Print session disconnect p50, p95, p99 benchmark summary table."""
        if not self.turns:
            logger.info("No completed voice turns in session to summarize.")
            return

        stt_turnarounds = [t.stt_turnaround_ms for t in self.turns if t.stt_turnaround_ms > 0]
        stt_inferences = [t.stt_inference_ms for t in self.turns if t.stt_inference_ms > 0]
        llm_ttfts = [t.llm_ttft_ms for t in self.turns if t.llm_ttft_ms > 0]
        tts_ttfas = [t.tts_ttfa_ms for t in self.turns if t.tts_ttfa_ms > 0]
        e2es = [t.e2e_latency_ms for t in self.turns if t.e2e_latency_ms > 0]

        latest_stt_model = self.turns[-1].stt_model
        latest_llm_model = self.turns[-1].llm_model
        latest_tts_model = self.turns[-1].tts_model

        summary = (
            f"\n======================= SESSION BENCHMARK LATENCY SUMMARY =======================\n"
            f"{'Metric':<30s} {'p50 (Median)':<15s} {'p95 (95th %)':<15s} {'p99 (99th %)':<15s}\n"
            f"---------------------------------------------------------------------------------\n"
            f"STT Turnaround ({latest_stt_model[:12]}): {self._calc_percentile(stt_turnarounds, 50):.1f} ms        {self._calc_percentile(stt_turnarounds, 95):.1f} ms        {self._calc_percentile(stt_turnarounds, 99):.1f} ms\n"
            f"STT Inference  ({latest_stt_model[:12]}): {self._calc_percentile(stt_inferences, 50):.1f} ms        {self._calc_percentile(stt_inferences, 95):.1f} ms        {self._calc_percentile(stt_inferences, 99):.1f} ms\n"
            f"LLM TTFT       ({latest_llm_model[:12]}): {self._calc_percentile(llm_ttfts, 50):.1f} ms        {self._calc_percentile(llm_ttfts, 95):.1f} ms        {self._calc_percentile(llm_ttfts, 99):.1f} ms\n"
            f"TTS TTFA       ({latest_tts_model[:12]}): {self._calc_percentile(tts_ttfas, 50):.1f} ms        {self._calc_percentile(tts_ttfas, 95):.1f} ms        {self._calc_percentile(tts_ttfas, 99):.1f} ms\n"
            f"E2E Response Latency (t4-t0) : {self._calc_percentile(e2es, 50):.1f} ms        {self._calc_percentile(e2es, 95):.1f} ms        {self._calc_percentile(e2es, 99):.1f} ms\n"
            f"---------------------------------------------------------------------------------\n"
            f"Total Conversation Turns: {len(self.turns)} | User Interruptions: {self.interruption_count}\n"
            f"=================================================================================\n"
        )
        try:
            print(summary, flush=True)
        except Exception:
            pass

        # Extract full conversation context history snapshot from final turn
        full_context = self.turns[-1].llm_context_snapshot if self.turns else []
        
        # Calculate tool calling accuracy & statistics from recorded tool calls
        if self.tool_calls_recorded:
            total_tools = len(self.tool_calls_recorded)
            succ_tools = sum(1 for tc in self.tool_calls_recorded if tc.get("is_success", False))
            fail_tools = total_tools - succ_tools
        else:
            total_tools = 0
            succ_tools = 0
            fail_tools = 0
            for msg in full_context:
                content = msg.get("content", "")
                if isinstance(content, list):
                    content = json.dumps(content)
                if "tool_result" in content or '"role": "tool"' in content or '"type": "tool_result"' in content or "lookup_patient" in content or "book_appointment" in content:
                    if '"type": "tool_result"' in content or '"status"' in content:
                        total_tools += 1
                        if '"status": "error"' in content or '"error"' in content:
                            fail_tools += 1
                        else:
                            succ_tools += 1
        
        tool_accuracy_pct = round((succ_tools / total_tools * 100.0), 1) if total_tools > 0 else 100.0

        # Save session benchmark report as local JSON report file in benchmark_reports/ folder
        try:
            import os
            from datetime import datetime

            session_id = f"session_{int(time.time())}"
            report_dict = {
                "session_id": session_id,
                "created_at": datetime.utcnow().isoformat(),
                "total_turns": len(self.turns),
                "stt_model": latest_stt_model,
                "llm_model": latest_llm_model,
                "tts_model": latest_tts_model,
                "latency_performance_metrics": {
                    "stt_p50_ms": round(self._calc_percentile(stt_turnarounds, 50), 1),
                    "stt_p95_ms": round(self._calc_percentile(stt_turnarounds, 95), 1),
                    "llm_p50_ms": round(self._calc_percentile(llm_ttfts, 50), 1),
                    "llm_p95_ms": round(self._calc_percentile(llm_ttfts, 95), 1),
                    "tts_p50_ms": round(self._calc_percentile(tts_ttfas, 50), 1),
                    "tts_p95_ms": round(self._calc_percentile(tts_ttfas, 95), 1),
                    "e2e_p50_ms": round(self._calc_percentile(e2es, 50), 1),
                    "e2e_p95_ms": round(self._calc_percentile(e2es, 95), 1),
                    "turns": [t.to_dict()["data"] for t in self.turns]
                },
                "tool_calling_metrics": {
                    "total_tool_calls": total_tools,
                    "successful_tool_calls": succ_tools,
                    "failed_tool_calls": fail_tools,
                    "tool_calling_accuracy_pct": tool_accuracy_pct
                },
                "full_conversation_history": full_context
            }

            reports_dir = "benchmark_reports"
            os.makedirs(reports_dir, exist_ok=True)
            filepath = os.path.join(reports_dir, f"{session_id}.json")
            with open(filepath, "w") as f:
                json.dump(report_dict, f, indent=2)
            logger.info(f"Saved session benchmark JSON report file to '{filepath}'.")
        except Exception as e:
            logger.error(f"Error saving session benchmark report: {e}", exc_info=True)
