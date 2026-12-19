from fastapi import APIRouter
import time
from src.config.settings import settings

router = APIRouter(tags=["health"])

start_time = time.time()

@router.get("/health")
async def health_check():
    """Health check endpoint returning system status and uptime."""
    return {
        "status": "online",
        "service": "Pipecat Voice Agent",
        "uptime_seconds": round(time.time() - start_time, 2)
    }

@router.get("/api/config")
async def get_active_config():
    """Returns active model pipeline configuration loaded from environment variables (.env)."""
    if settings.use_parakeet:
        stt_name = f"Parakeet TDT ({settings.PARAKEET_MODEL})"
    else:
        stt_name = f"Faster-Whisper ({settings.WHISPER_MODEL})"

    if settings.use_anthropic:
        llm_name = f"Claude ({settings.ANTHROPIC_MODEL})"
    else:
        llm_name = f"Ollama ({settings.OLLAMA_MODEL})"

    if settings.use_chatterbox:
        tts_name = f"Chatterbox Turbo ({settings.CHATTERBOX_MODEL})"
    elif settings.use_kokoro:
        tts_name = f"Kokoro 82M ({settings.KOKORO_MODEL})"
    elif settings.use_edge:
        tts_name = f"EdgeTTS ({settings.EDGE_VOICE})"
    else:
        tts_name = "Chatterbox Turbo"

    return {
        "stt": stt_name,
        "llm": llm_name,
        "tts": tts_name,
        "stt_provider": settings.STT_PROVIDER,
        "llm_provider": settings.LLM_PROVIDER,
        "tts_provider": settings.TTS_PROVIDER,
    }
