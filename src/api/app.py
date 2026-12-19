import os
import logging
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from src.core.database import init_db
from src.api.routes import bookings, health, benchmark
from src.api.websocket import voice
from src.config.settings import settings
from src.services.tts_service import KokoroTTSService

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("pipecat_app")

# Initialize database
init_db()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Pre-load configured STT Model
    if settings.use_parakeet:
        try:
            logger.info(f"Pre-loading configured STT model: NVIDIA Parakeet TDT ({settings.PARAKEET_MODEL})...")
            from src.services.parakeet_stt import ParakeetSTTService
            ParakeetSTTService.preload(model_name=settings.PARAKEET_MODEL, device=settings.WHISPER_DEVICE)
        except Exception as e:
            logger.warning(f"Could not pre-load Parakeet STT: {e}")
    elif settings.use_whisper:
        try:
            logger.info(f"Pre-loading configured STT model: Faster-Whisper ({settings.WHISPER_MODEL})...")
            from src.services.streaming_whisper_stt import StreamingWhisperSTTService
            StreamingWhisperSTTService.preload(
                model_name=settings.WHISPER_MODEL,
                device=settings.WHISPER_DEVICE,
                compute_type=settings.WHISPER_COMPUTE_TYPE,
            )
        except Exception as e:
            logger.warning(f"Could not pre-load Faster-Whisper model '{settings.WHISPER_MODEL}': {e}")

    # 2. Pre-load configured TTS Model
    if settings.use_chatterbox:
        try:
            logger.info(f"Pre-warming configured TTS model: Chatterbox Turbo ({settings.CHATTERBOX_MODEL})...")
            from src.services.tts_service import ChatterboxTurboTTSService
            ChatterboxTurboTTSService.preload(device=settings.CHATTERBOX_DEVICE)
        except Exception as e:
            logger.warning(f"Could not pre-warm ChatterboxTurboTTS: {e}")
    elif settings.use_kokoro:
        try:
            logger.info(f"Pre-warming configured TTS model: Kokoro-82M ({settings.KOKORO_MODEL}, {settings.KOKORO_VOICE})...")
            KokoroTTSService.preload(lang_code=settings.KOKORO_LANG_CODE, device=settings.CHATTERBOX_DEVICE, voice=settings.KOKORO_VOICE)
        except Exception as e:
            logger.warning(f"Could not pre-warm KokoroTTS: {e}")
    elif settings.use_edge:
        logger.info(f"Configured TTS model: Microsoft EdgeTTS ({settings.EDGE_VOICE}). No local weights pre-loading required.")

    # 3. Pre-warm configured LLM Model (if local Ollama/gpt_oss)
    if not settings.use_anthropic:
        ollama_url = f"{settings.ollama_openai_base_url}/chat/completions"
        try:
            logger.info(f"Pre-warming configured Ollama LLM ({settings.OLLAMA_MODEL}) into GPU VRAM at {ollama_url}...")
            async with httpx.AsyncClient(timeout=15.0) as client:
                await client.post(
                    ollama_url,
                    json={
                        "model": settings.OLLAMA_MODEL,
                        "messages": [{"role": "user", "content": "ping"}],
                        "max_tokens": 1,
                    }
                )
            logger.info(f"Ollama model '{settings.OLLAMA_MODEL}' pre-warmed successfully.")
        except Exception as e:
            logger.warning(f"Ollama model '{settings.OLLAMA_MODEL}' pre-warm ping notice: {e}")
    else:
        logger.info(f"Configured LLM model: Anthropic Claude ({settings.ANTHROPIC_MODEL}). Prompt caching enabled: {settings.ENABLE_PROMPT_CACHING}.")

    yield

app = FastAPI(
    title="Pipecat Voice Agent Latency Benchmark Platform",
    description="Real-time Voice Agent Benchmark & Model Testing Platform",
    version="1.0.0",
    lifespan=lifespan,
)

# Serve static UI files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Include Routers
app.include_router(health.router)
app.include_router(benchmark.router)
app.include_router(bookings.router)
app.include_router(voice.router)

@app.get("/")
async def get_index():
    """Serves the main web client HTML interface."""
    return FileResponse("static/index.html")
