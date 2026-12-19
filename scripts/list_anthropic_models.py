import os
from dotenv import load_dotenv
from anthropic import Anthropic

load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")

if not api_key:
    print("Error: ANTHROPIC_API_KEY is not set in your .env file.")
else:
    try:
        client = Anthropic(api_key=api_key)
        models = client.models.list()
        print("\n=== Available Anthropic Models for Your API Key ===")
        for model in models.data:
            print(f" • ID: {model.id:<30s} | Name: {model.display_name}")
    except Exception as e:
        print(f"Error fetching models: {e}")
