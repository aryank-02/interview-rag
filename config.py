import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# Configure Google AI Studio API Key
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

EMBED_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "models/gemini-flash-latest"
DB_NAME = "interview_db"
