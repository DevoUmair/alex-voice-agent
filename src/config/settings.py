import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    """Application settings loaded from environment variables."""
    ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
    ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-haiku-4-5-20251001")
    ENABLE_PROMPT_CACHING: bool = os.getenv("ENABLE_PROMPT_CACHING", "true").lower() in ("true", "1", "t", "yes")
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "anthropic").lower()
    OLLAMA_URL: str = os.getenv("OLLAMA_URL", os.getenv("OLAMA_URL", os.getenv("GPT_OSS_URL", "http://10.0.17.26:11435")))
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", os.getenv("GPT_OSS_MODEL", "qwen2.5:14b"))
    # TTS Configurations (Open-Source / Local)
    TTS_PROVIDER: str = os.getenv("TTS_PROVIDER", "chatterbox").lower()
    CHATTERBOX_MODEL: str = os.getenv("CHATTERBOX_MODEL", "chatterbox-turbo-350m")
    CHATTERBOX_DEVICE: str = os.getenv("CHATTERBOX_DEVICE", "cuda")
    CHATTERBOX_REF_AUDIO_PATH: str = os.getenv("CHATTERBOX_REF_AUDIO_PATH", "")

    KOKORO_MODEL: str = os.getenv("KOKORO_MODEL", "kokoro-82m")
    KOKORO_VOICE: str = os.getenv("KOKORO_VOICE", "af_heart")
    KOKORO_LANG_CODE: str = os.getenv("KOKORO_LANG_CODE", "a")

    EDGE_MODEL: str = os.getenv("EDGE_MODEL", "edge-tts")
    EDGE_VOICE: str = os.getenv("EDGE_VOICE", "en-US-AvaNeural")

    # STT Configurations (Open-Source / Local)
    STT_PROVIDER: str = os.getenv("STT_PROVIDER", "parakeet").lower()
    PARAKEET_MODEL: str = os.getenv("PARAKEET_MODEL", "nvidia/parakeet-tdt-0.6b-v3")

    WHISPER_MODEL: str = os.getenv("WHISPER_MODEL", "distil-medium.en")
    WHISPER_DEVICE: str = os.getenv("WHISPER_DEVICE", "cuda")
    WHISPER_COMPUTE_TYPE: str = os.getenv("WHISPER_COMPUTE_TYPE", "float16")

    SQLITE_DB_PATH: str = os.getenv("SQLITE_DB_PATH", "patient_healthcare.db")
    HOST: str = os.getenv("HOST", "127.0.0.1")
    PORT: int = int(os.getenv("PORT", 4795))

    @property
    def use_parakeet(self) -> bool:
        """True when STT_PROVIDER is set to parakeet."""
        return self.STT_PROVIDER == "parakeet"

    @property
    def use_whisper(self) -> bool:
        """True when STT_PROVIDER is set to whisper or whisper_local."""
        return self.STT_PROVIDER in ("whisper", "whisper_local")

    @property
    def use_kokoro(self) -> bool:
        """True when TTS_PROVIDER is set to kokoro."""
        return self.TTS_PROVIDER == "kokoro"

    @property
    def use_chatterbox(self) -> bool:
        """True when TTS_PROVIDER is set to chatterbox."""
        return self.TTS_PROVIDER == "chatterbox"

    @property
    def use_edge(self) -> bool:
        """True when TTS_PROVIDER is set to edge."""
        return self.TTS_PROVIDER == "edge"

    @property
    def use_anthropic(self) -> bool:
        """True when LLM_PROVIDER is anthropic and an API key is present."""
        return self.LLM_PROVIDER == "anthropic" and bool(self.ANTHROPIC_API_KEY.strip())

    @property
    def ollama_openai_base_url(self) -> str:
        """OpenAI-compatible base URL for the Ollama server."""
        base_url = self.OLLAMA_URL.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
        return base_url

settings = Settings()
