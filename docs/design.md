# 📐 Detailed Design Specification: Streaming Voice Agent Pipeline

This document specifies the technical design, event-driven streaming mechanics, data structures, and benchmarking schema for the **Alex Healthcare Patient Voice Assistant**.

---

## 1. Streaming Mechanics Breakdown

### A. 0.25-Second Window Streaming Speech-to-Text (STT)
* **Audio Buffer Ingestion**: Audio frames received over the WebSocket are buffered in 250ms chunks.
* **Continuous Processing**: `StreamingWhisperSTT` decodes incoming audio incrementally on CUDA GPU (`float16`).
* **Transcript Finalization ($t_0$)**: Upon detecting `VADUserStoppedSpeakingFrame`, the STT engine commits the final text transcript (`TranscriptionFrame`) and calculates turnaround latency ($t_1 - t_0$).

---

### B. LLM Ingestion & Streaming Token Generation (TTFT)
* **Context Ingestion**: `LLMUserAggregator` passes `TranscriptionFrame` and conversation history (`LLMContext`) to `AnthropicLLMService`.
* **Streaming Token Output**: The LLM emits token frames incrementally.
* **Time-To-First-Token ($t_2$)**: `LatencyMonitorProcessor` captures the exact timestamp of the first `TextFrame` ($t_2$) and records **LLM TTFT** ($t_2 - t_0$).

---

### C. Sentence Chunker Processor
* **Phrase Boundary Grouping**: `SentenceChunkerProcessor(min_phrase_chars=6)` buffers streaming text tokens until a natural punctuation mark (`.`, `,`, `?`, `!`) or phrase boundary is reached.
* **Downstream Pushing**: Emits phrase `TextFrame` objects immediately to the TTS engine, enabling phrase-by-phrase speech synthesis without waiting for the full LLM sentence response to finish generating.

---

### D. Streaming TTS & Time-To-First-Audio (TTFA)
* **Local Neural Synthesis**: `KokoroTTSService` / `ChatterboxTTSService` synthesizes neural audio chunks for incoming text phrases.
* **First Audio Chunk ($t_3$)**: The timestamp of the first `TTSAudioRawFrame` emitted by the TTS engine ($t_3$) determines **TTS TTFA** ($t_3 - t_2$).
* **WebSocket Dispatch ($t_4$)**: Audio chunks are pushed directly to the WebSocket output transport for immediate playback on the client browser.

---

## 2. Mathematical Latency Metrics Definitions

| Metric | Formula | Description |
| :--- | :--- | :--- |
| **VAD Stop Delay** | Fixed 300ms | Silence duration required to confirm user stopped speaking ($t_0$). |
| **STT Turnaround** | $t_1 - t_0$ | Time from VAD speech stop ($t_0$) to final transcription emission ($t_1$). |
| **LLM TTFT** | $t_2 - t_0$ | Time from VAD speech stop ($t_0$) to first LLM token frame ($t_2$). |
| **TTS TTFA** | $t_3 - t_2$ | Time from first LLM text token ($t_2$) to first synthesized audio frame ($t_3$). |
| **Speech-to-Speech E2E** | $t_4 - t_0$ | Total perceived response time from user silence ($t_0$) to agent audio output ($t_4$). |

$$\text{Total E2E Response Latency } (t_4 - t_0) = \text{STT Turnaround} + \text{LLM TTFT} + \text{TTS TTFA} + \text{Transport Overhead}$$

---

## 3. Tool Execution & Metric Reporting System

### A. Spoken Tool Acknowledgements
System prompt instructions enforce natural spoken fillers when executing database queries:
```
"When taking action (such as looking up records or checking appointment availability), 
state what you are doing in 1 short, natural sentence as you execute the tool call."
```

### B. Benchmark JSON Report Schema (`benchmark_reports/session_<id>.json`)

Session metrics are persisted at call teardown in a structured JSON schema:

```json
{
  "session_id": "session_1787675225",
  "created_at": "2026-08-25T21:28:45.123456",
  "total_turns": 10,
  "stt_model": "distil-medium.en",
  "llm_model": "claude-haiku-4-5-20251001",
  "tts_model": "kokoro-82m (af_heart)",
  "latency_performance_metrics": {
    "stt_p50_ms": 80.3,
    "stt_p95_ms": 103.6,
    "llm_p50_ms": 1194.1,
    "llm_p95_ms": 1448.1,
    "tts_p50_ms": 131.3,
    "tts_p95_ms": 142.9,
    "e2e_p50_ms": 1385.4,
    "e2e_p95_ms": 1642.3,
    "turns": [
      {
        "turn_id": 1,
        "vad": { "stop_delay_ms": 300.0 },
        "stt": {
          "provider": "faster-whisper",
          "model": "distil-medium.en",
          "audio_duration_ms": 1280.0,
          "turnaround_ms": 80.5,
          "inference_ms": 80.5,
          "rtf": 0.063
        },
        "llm": {
          "provider": "anthropic",
          "model": "claude-haiku-4-5-20251001",
          "ttft_ms": 1084.1,
          "generation_ms": 1200.0
        },
        "tts": {
          "provider": "kokoro",
          "model": "kokoro-82m (af_heart)",
          "ttfa_ms": 112.5,
          "generation_ms": 450.0
        },
        "e2e_latency_ms": 1277.4,
        "interrupted": false
      }
    ]
  },
  "tool_calling_metrics": {
    "total_tool_calls": 2,
    "successful_tool_calls": 2,
    "failed_tool_calls": 0,
    "tool_calling_accuracy_pct": 100.0
  },
  "full_conversation_history": [
    { "role": "system", "content": "..." },
    { "role": "user", "content": "John Smith, March 12th 1985" },
    { "role": "assistant", "content": "Thank you, John. Let me look up your record now." }
  ]
}
```

---

## 4. Automated CLI Evaluation Tool

The system includes a CLI tool (`scripts/evaluate_tool_accuracy.py`) to parse all benchmark report JSON files and print a comparative summary of tool call accuracy across LLM models:

```bash
uv run python scripts/evaluate_tool_accuracy.py
```
