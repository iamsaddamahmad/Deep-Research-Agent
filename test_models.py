import os
from dotenv import load_dotenv
from google import genai

# Load environment variables from .env
load_dotenv()

api_key = os.getenv("GOOGLE_API_KEY")

if not api_key:
    raise ValueError(
        "GOOGLE_API_KEY is missing. "
        "Please add it to your .env file."
    )

client = genai.Client(
    api_key=api_key
)

for model in client.models.list():
    print(model.name)
