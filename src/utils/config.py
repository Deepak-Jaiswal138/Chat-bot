"""
config.py — Centralised configuration loaded from .env file.

All settings in ONE place — easy to change without touching other files.
"""

import os
from dotenv import load_dotenv

# Load variables from .env file into environment
load_dotenv()


class Config:
    """All project settings, loaded from environment variables."""

    # ─── LLM Provider ────────────────────────────────────────────────────────
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")  # "openai" or "gemini"

    # ─── OpenAI ──────────────────────────────────────────────────────────────
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # ─── Google Gemini ────────────────────────────────────────────────────────
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    # ─── Embeddings ──────────────────────────────────────────────────────────
    # This is a FREE, local model — no API key needed!
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    # ─── ChromaDB Vector Database ─────────────────────────────────────────────
    CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./chroma_db")
    CHROMA_COLLECTION_NAME: str = os.getenv("CHROMA_COLLECTION_NAME", "rag_chatbot")

    # ─── RAG Settings ─────────────────────────────────────────────────────────
    # How many document chunks to retrieve per question
    RETRIEVAL_TOP_K: int = int(os.getenv("RETRIEVAL_TOP_K", "4"))

    # Chunk size in characters
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))

    # Overlap between consecutive chunks (preserves context at boundaries)
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

    # ─── Paths ────────────────────────────────────────────────────────────────
    DATA_DIR: str = "./data"


# Singleton — import this anywhere
config = Config()
