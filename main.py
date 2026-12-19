import uvicorn
from src.config.settings import settings

def main():
    """Application main entry point."""
    print(f"🚀 Starting Pipecat Voice Agent on http://{settings.HOST}:{settings.PORT}")
    uvicorn.run("src.api.app:app", host=settings.HOST, port=settings.PORT, reload=True)

if __name__ == "__main__":
    main()
