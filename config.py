import os
from google import genai
from dotenv import load_dotenv
from logger import get_logger

log = get_logger(__name__)

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    log.error("GEMINI_API_KEY not found in .env file.")
    raise ValueError("Missing Gemini API Key")

# Initialize the new GenAI Client
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# Configuration settings
CONFIG = {
    "proposer_model": "gemini-2.5-flash", 
    "scorer_model": "phi3",               
    "ollama_base_url": "http://localhost:11434/api/generate"
}

log.info("Configuration loaded successfully.")