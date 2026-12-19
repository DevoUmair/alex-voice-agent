.PHONY: help install run test init-db clean docker-dev docker-prod

help:
	@echo "Available commands:"
	@echo "  make install     - Install dependencies with uv"
	@echo "  make run         - Run the development server"
	@echo "  make test        - Run the pytest suite"
	@echo "  make init-db     - Initialize the SQLite database"
	@echo "  make docker-dev  - Start the docker compose dev environment"
	@echo "  make docker-prod - Build the production Docker image"
	@echo "  make clean       - Remove Python cache files"

install:
	uv sync

run:
	uv run python main.py

test:
	uv run pytest

init-db:
	uv run python scripts/init_db.py

docker-dev:
	docker compose -f docker/docker-compose.yml up --build

docker-prod:
	docker build -f docker/Dockerfile.prod -t healthcare-voice-assistant:latest .

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .pytest_cache
