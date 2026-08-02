"""
chain.py — The RAG Pipeline (puts everything together)

CONCEPT: This is where RAG "magic" happens.

The RAG pipeline:
  1. User asks a question
  2. Question is embedded -> vector
  3. Vector DB finds most similar document chunks
  4. Chunks + Question are formatted into a prompt
  5. Prompt is sent to LLM
  6. LLM generates an answer GROUNDED in the retrieved chunks

Uses pure LCEL (LangChain Expression Language) for langchain 1.x compatibility:
  retriever | RunnablePassthrough | prompt | llm | StrOutputParser
"""

from typing import Dict, Any, List

from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_chroma import Chroma

from src.llm.model import get_llm
from src.utils.config import config


# ─── RAG Prompt Template ──────────────────────────────────────────────────────
# {context} = retrieved document chunks formatted as text
# {question} = user's question
RAG_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful assistant that answers questions based ONLY on the provided context.

Context (retrieved from documents):
{context}

Instructions:
- Answer based ONLY on the context above
- If the context doesn't contain enough information, say "I don't have enough information to answer that based on the provided documents."
- Be concise and accurate
- Do NOT make up information"""),
    ("human", "{question}"),
])


def _format_docs(docs: List[Document]) -> str:
    """Join retrieved document chunks into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


def build_rag_chain(vectorstore: Chroma) -> Runnable:
    """
    Build the complete RAG chain using pure LCEL (langchain 1.x).

    Architecture:
        question
            |
            +--> retriever --> docs -------> format_docs --> context
            |                                                    |
            +----------------------------------------------------> prompt --> llm --> answer

    Args:
        vectorstore: Loaded ChromaDB vectorstore

    Returns:
        A Runnable that accepts {"question": str} and returns {"answer": str, "context": List[Document]}
    """
    print("\n🔗 Building RAG chain...")

    # 1. LLM — generates the final answer
    llm = get_llm()

    # 2. Retriever — searches ChromaDB for relevant chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVAL_TOP_K},
    )

    # 3. Build the LCEL chain
    # RunnableParallel runs both branches at once and merges their outputs:
    #   "context" branch: retrieve docs (kept raw for source extraction)
    #   "question" branch: pass the question through unchanged
    setup = RunnableParallel(
        context=retriever,
        question=RunnablePassthrough(),
    )

    # Full chain: setup -> prompt (formats context docs + question) -> llm -> parse
    rag_chain = (
        setup
        | {
            "answer": (
                {
                    "context": lambda x: _format_docs(x["context"]),
                    "question": lambda x: x["question"],
                }
                | RAG_PROMPT_TEMPLATE
                | llm
                | StrOutputParser()
            ),
            "context": lambda x: x["context"],
        }
    )

    print("✅ RAG chain ready!")
    return rag_chain


def ask_question(chain: Runnable, question: str) -> Dict[str, Any]:
    """
    Ask a question using the RAG chain.

    Args:
        chain: Built RAG chain (Runnable)
        question: User's question string

    Returns:
        Dict with:
          'answer'           — the LLM's response string
          'sources'          — list of unique source filenames
          'source_documents' — the raw retrieved Document objects
    """
    print(f"\n❓ Question: {question}")
    print("🔍 Retrieving relevant documents...")

    result = chain.invoke(question)

    # Extract unique sources from retrieved context documents
    sources = []
    for doc in result.get("context", []):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        source_str = f"{source}" + (f" (page {page + 1})" if page != "" else "")
        if source_str not in sources:
            sources.append(source_str)

    return {
        "answer": result["answer"],
        "sources": sources,
        "source_documents": result.get("context", []),
    }
