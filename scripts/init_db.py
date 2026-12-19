import sys
import os

# Ensure root workspace is on python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.core.database import init_db

if __name__ == "__main__":
    init_db()
    print("Database initialization complete.")
