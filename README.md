# 🎙️ Alex: Healthcare Patient Voice Assistant

A real-time AI voice assistant built on **Pipecat** and **FastAPI**. "Alex" talks with a caller over a WebSocket to identify the patient, read their record, check appointment availability, book a slot and end the call. Data is stored in SQLite, and every session produces a latency and tool-accuracy report.

```
Caller audio → DeepFilterNet → Silero VAD → STT → SmartTurn V3 → LLM (+ tools)
             → Sentence chunker → TTS → Caller
```

## Demo

[![Watch the demo video](docs/demo/demo-thumbnail.png)](docs/demo/demo.mp4)

*Click the image to watch a two-minute voice call (with sound).*

## Architecture

![Voice agent architecture diagram](docs/excalidraw/Architecture.png)

## Features

- **Streaming pipeline** with barge-in, semantic turn detection and phrase-by-phrase speech synthesis.
- **Swappable models**, selected only through `.env` and pre-loaded at server startup.
- **Healthcare tools:** `lookup_patient`, `create_patient`, `get_patient_record`, `check_appointment_availability`, `book_appointment`, `end_call`.
- **Web dashboard** showing the live call, patients, appointments and benchmark reports.
- **Benchmark reports** with p50/p95 latency per stage, tool success rate and the conversation history.

## Supported providers

| Stage | `.env` setting | Options |
| :--- | :--- | :--- |
| Speech-to-text | `STT_PROVIDER` | `parakeet` (default), `whisper_local` |
| Language model | `LLM_PROVIDER` | `anthropic` (default), `ollama` |
| Text-to-speech | `TTS_PROVIDER` | `chatterbox` (default), `kokoro`, `edge` |

If `LLM_PROVIDER=anthropic` but `ANTHROPIC_API_KEY` is empty, the server uses Ollama instead.

## Quick start

Requirements: Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). An NVIDIA GPU is recommended for the local models.

```bash
# 1. Install dependencies
uv sync

# 2. Create your configuration
cp .env.example .env      # then add your API keys

# 3. Start the server
uv run python main.py
```

Open <http://127.0.0.1:4795> for the dashboard. The voice WebSocket is at `ws://127.0.0.1:4795/ws`.

The database (`patient_healthcare.db`) is created and seeded with sample data on first start.

### Optional packages

Some components are not listed in `pyproject.toml`. Install the ones you need:

| Component | Needed for | Install |
| :--- | :--- | :--- |
| NVIDIA NeMo | `STT_PROVIDER=parakeet` | `uv pip install "nemo_toolkit[asr]"` |
| Kokoro | `TTS_PROVIDER=kokoro` | `uv pip install kokoro` |
| DeepFilterNet | Noise suppression (audio passes through unfiltered without it) | `uv pip install deepfilternet` |

Run `uv sync` first: running it again later removes packages added this way.

To run without NeMo, set `STT_PROVIDER=whisper_local`.

For GPU use, check that the installed PyTorch build has CUDA support (`uv run python -c "import torch; print(torch.cuda.is_available())"`). If you have no GPU, set `WHISPER_DEVICE=cpu`, `WHISPER_COMPUTE_TYPE=int8` and `CHATTERBOX_DEVICE=cpu`, or use `TTS_PROVIDER=edge`.

## Configuration

See [.env.example](.env.example) for the full list. The main settings:

| Variable | Purpose |
| :--- | :--- |
| `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` | Claude access and model |
| `ENABLE_PROMPT_CACHING` | Anthropic prompt caching |
| `OLLAMA_URL`, `OLLAMA_MODEL` | Local LLM server and model |
| `PARAKEET_MODEL`, `WHISPER_MODEL` | Speech-to-text model |
| `KOKORO_VOICE`, `EDGE_VOICE`, `CHATTERBOX_REF_AUDIO_PATH` | Voice selection |
| `HF_TOKEN` | Hugging Face model downloads |
| `HOST`, `PORT`, `SQLITE_DB_PATH` | Server and database |

## HTTP API

| Endpoint | Returns |
| :--- | :--- |
| `GET /health` | Status and uptime |
| `GET /api/config` | Active STT, LLM and TTS models |
| `GET /api/patients` | Patients |
| `GET /api/appointments` (or `/api/bookings`) | Booked appointments |
| `GET /api/benchmark-reports`, `/api/benchmark-reports/latest` | Session reports |

The API has no authentication. Keep it on `127.0.0.1` or put it behind an authenticating proxy, especially with real patient data.

## Project structure

```
main.py            Server entry point
src/
  api/             FastAPI app, REST routes, voice WebSocket
  config/          Settings loaded from .env
  connectors/      end_call tool
  core/            Database, metrics, system prompt
  processors/      Latency monitor
  services/        STT, TTS, noise filter, tools, patient logic
  utils/           Serializer and helpers
static/            Web dashboard
scripts/           Setup, connectivity checks, benchmarks
tests/             Unit and integration tests
docker/            Dockerfiles and compose file
docs/              Architecture and design notes
```

## Development

```bash
uv run pytest                                     # test suite
uv run python scripts/init_db.py                  # create the database
uv run python scripts/check_anthropic.py          # check the API key
uv run python scripts/list_anthropic_models.py    # list available models
uv run python scripts/evaluate_tool_accuracy.py   # tool accuracy across sessions
uv run python scripts/benchmark_pipeline_latency.py
uv run python scripts/benchmark_claude_ttft.py
uv run python scripts/benchmark_prompt_caching.py
```

The `check_` and `benchmark_claude`/`benchmark_prompt` scripts make real API calls.

`make help` lists shortcuts for the common tasks.

## Docker

```bash
make docker-dev     # development server with the source mounted
make docker-prod    # build the production image
```

Both use port 4795 and install only the dependencies in `pyproject.toml`, so set `STT_PROVIDER=whisper_local` and `TTS_PROVIDER=chatterbox` or `edge` in `.env`.

## Benchmark reports

Each call writes `benchmark_reports/session_<id>.json`. These files contain the conversation transcript, which may include patient names and dates of birth, so the folder is excluded from git and Docker images.

## Roadmap

- Voice enrollment with reference audio.
- Pad very short replies ("yes" / "no") with silent frames to reduce transcription hallucinations.

## Documentation

- [Architecture and pipeline overview](docs/architecture.md)
- [Detailed design specification](docs/design.md)

## License

MIT
