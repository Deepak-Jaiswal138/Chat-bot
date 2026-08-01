"""
model.py — LLM (Large Language Model) Wrapper

CONCEPT: The LLM is the "brain" that generates the final answer.
In RAG, we DON'T ask the LLM to search — we provide it with retrieved context,
and ask it to answer BASED ON that context only.

This prevents hallucination because the LLM is given the facts to use.
"""

from langchain_core.language_models import BaseLanguageModel
from src.utils.config import config


def get_llm() -> BaseLanguageModel:
    """
    Load the configured LLM — either OpenAI or Google Gemini.

    The LLM is only used for GENERATING text, not for retrieval.
    Retrieval is handled by the embedding model + ChromaDB.

    Returns:
        LangChain-compatible LLM instance
    """
    provider = config.LLM_PROVIDER.lower()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        if not config.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY not set in .env file!\n"
                "Get your key at: https://platform.openai.com/api-keys"
            )

        print(f"🤖 Using OpenAI LLM: {config.OPENAI_MODEL}")
        return ChatOpenAI(
            model=config.OPENAI_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=0.1,  # Low = more factual, less creative
        )

    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        if not config.GOOGLE_API_KEY:
            raise ValueError(
                "GOOGLE_API_KEY not set in .env file!\n"
                "Get your key at: https://aistudio.google.com/app/apikey"
            )

        print(f"🤖 Using Google Gemini LLM: {config.GEMINI_MODEL}")
        return ChatGoogleGenerativeAI(
            model=config.GEMINI_MODEL,
            google_api_key=config.GOOGLE_API_KEY,
            temperature=0.1,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: '{provider}'. "
            "Set LLM_PROVIDER=openai or LLM_PROVIDER=gemini in .env"
        )
