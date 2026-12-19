# 🏗️ Architecture & Pipeline Overview: Healthcare Patient Voice Assistant

This document provides a comprehensive technical breakdown of the system architecture, component layers, streaming pipeline mechanics, and execution flow of the **Alex Healthcare Patient Voice Assistant**.

---

## 1. System Architecture Diagram

```
                             ┌──────────────────────────────┐
                             │    Client Browser / Web UI   │
                             │  Audio Streaming & WebSockets│
                             └──────────────┬───────────────┘
                                            │ Bi-Directional PCM Audio
                                            ▼
                             ┌──────────────────────────────┐
                             │  FastAPI WebSocket Endpoint  │
                             │   (src/api/websocket/voice)  │
                             └──────────────┬───────────────┘
                                            │
                                            ▼
┌──────────────────────────────────────────────────────────────────────────────────────────┐
│                                   Pipecat Voice Pipeline                                 │
│                                                                                          │
│ ┌────────────────┐    ┌──────────────┐    ┌──────────────┐    ┌────────────────────────┐ │
│ │  WebSockets    │───►│  Silero VAD  │───►│  Streaming   │───►│ LLM User Aggregator    │ │
│ │ Input Transport│    │  (conf=0.7)  │    │  STT (Whisper│    │ (SmartTurn V3)         │ │
│ └────────────────┘    └──────────────┘    └──────────────┘    └───────────┬────────────┘ │
│                                                                           │              │
│ ┌────────────────┐    ┌──────────────┐    ┌──────────────┐                │              │
│ │  WebSockets    │◄───│  Streaming   │◄───│   Sentence   │◄───────────────┴─────────────┐│
│ │Output Transport│    │  TTS Engine  │    │   Chunker    │     LLM Service              ││
│ └────────────────┘    └──────────────┘    └──────────────┘   (Claude 3.5 / Ollama)      ││
└───────────────────────────────────────────────────────────────────────────┬──────────────┘│
                                                                            │ Tool Execution│
                                                                            ▼               │
                                                            ┌──────────────────────────────┐│
                                                            │   Healthcare Database Suite  ││
                                                            │  (SQLite - patient_health)   ││
                                                            │  - lookup_patient            ││
                                                            │  - create_patient            ││
                                                            │  - get_patient_record        ││
                                                            │  - check_appointment_avail   ││
                                                            │  - book_appointment          ││
                                                            │  - end_call                  ││
                                                            └──────────────────────────────┘│
```

---

## 2. Streaming Audio Pipeline Components

The pipeline processes audio concurrently in event-driven streaming stages:

| Stage | Component | Technical Specification | Function |
| :--- | :--- | :--- | :--- |
| **VAD** | Silero VAD | `conf=0.7`, `start=0.2s`, `stop=0.6s` | Detects user speech boundaries and triggers barge-in audio interrupts. |
| **STT** | Parakeet TDT / Faster-Whisper | `parakeet-tdt-0.6b-v3` or `distil-medium.en` | Processes audio in 0.25-second PCM windows; commits final transcript upon VAD speech end ($t_0$). |
| **LLM** | Anthropic Claude / Ollama | `claude-haiku-4-5-20251001` | Processes conversation context, emits LLM token stream ($t_2$ TTFT), and invokes tool calls when needed. |
| **Chunker** | Sentence Chunker | `min_phrase_chars=6` | Groups streaming LLM tokens into natural phrase chunks at punctuation boundaries for smooth speech synthesis. |
| **TTS** | Chatterbox / Kokoro-82M / Edge | `chatterbox-turbo-350m` by default | Synthesizes neural audio chunks ($t_3$ TTFA) and streams audio frames directly to the client ($t_4$). |

---

## 3. Real-Time Overlapped Streaming Timeline ($t_0 \to t_4$)

The voice assistant achieves **sub-1.5s total perceived latency** by overlapping component execution:

```
  Caller Voice End (t0)
         │
         ├──► [ STT Turnaround ] (~80 ms)
         │           │
         │           ▼ (Final Text Transcript)
         ├───────────► [ LLM Time-To-First-Token (TTFT) ] (~1,100 ms)
         │                                 │
         │                                 ▼ (First Phrase Chunk Tokenized)
         ├─────────────────────────────────► [ Sentence Chunker ] (~5 ms)
         │                                           │
         │                                           ▼ (Punctuation Phrase Dispatched)
         ├───────────────────────────────────────────► [ TTS Time-To-First-Audio (TTFA) ] (~100 ms)
         │                                                                │
         │                                                                ▼ (First PCM Audio Chunk Sent)
  Agent Audio Starts (t4) ◄────────────────────────────────────────────────
```

---

## 4. Environment-Driven Model Lifespan Management

To prevent CUDA memory bloat and eliminate dynamic runtime dropdown overhead, model instances are governed strictly via `.env`:

```
                           Server Startup (Lifespan Lifecyle)
                                           │
                        ┌──────────────────┴──────────────────┐
                        │ Read .env Active Provider Config    │
                        └──────────────────┬──────────────────┘
                                           │
         ┌─────────────────────────────────┼─────────────────────────────────┐
         ▼                                 ▼                                 ▼
┌─────────────────┐               ┌─────────────────┐               ┌─────────────────┐
│ Load Active STT │               │ Pre-Warm Active │               │ Initialize LLM  │
│ (Faster-Whisper)│               │  TTS (Kokoro)   │               │ Client (Claude) │
└─────────────────┘               └─────────────────┘               └─────────────────┘
```

* **VRAM Optimization**: Only the single configured STT model (e.g. Faster-Whisper `distil-medium.en`) and TTS model (e.g. Kokoro `82M`) are loaded into VRAM on startup.
* **Metadata API**: The active server configuration is exposed read-only via `GET /api/config` and displayed as status badges in the Web UI.

---

## 5. Healthcare Tool Suite & Metric Tracking

All tool invocations (`lookup_patient`, `create_patient`, `get_patient_record`, `check_appointment_availability`, `book_appointment`, `end_call`) are wrapped by `PipecatToolSuite`:

1. **Direct Execution Wrapping**: Captures tool parameters, execution duration, and status (`success` vs. `error`).
2. **Metrics Collector Integration**: Passes execution metrics to `LatencyMetricsCollector.record_tool_execution()`.
3. **Session Benchmarks**: Tool execution metrics and tool accuracy percentage (`tool_calling_accuracy_pct`) are persisted in `benchmark_reports/session_<id>.json`.
