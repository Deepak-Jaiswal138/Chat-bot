"""
chain.py — The RAG Pipeline (puts everything together)

CONCEPT: This is where RAG "magic" happens.

The RAG pipeline:
  1. User asks a question
  2. Question is embedded → vector
  3. Vector DB finds most similar document chunks
  4. Chunks + Question are formatted into a prompt
  5. Prompt is sent to LLM
  6. LLM generates an answer GROUNDED in the retrieved chunks

LangChain's RetrievalQA chain handles steps 3-6 for us!
"""

from typing import Dict, Any
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_chroma import Chroma

from src.llm.model import get_llm
from src.utils.config import config


# ─── RAG Prompt Template ──────────────────────────────────────────────────────
# This is the prompt sent to the LLM with retrieved context injected.
# {context} = retrieved document chunks
# {question} = user's question
RAG_PROMPT_TEMPLATE = """You are a helpful assistant that answers questions based ONLY on the provided context.

Context (retrieved from documents):
{context}

Question: {question}

Instructions:
- Answer based ONLY on the context above
- If the context doesn't contain enough information, say "I don't have enough information to answer that based on the provided documents."
- Be concise and accurate
- Do NOT make up information

Answer:"""


def build_rag_chain(vectorstore: Chroma) -> RetrievalQA:
    """
    Build the complete RAG chain.

    Components:
    - Retriever: searches ChromaDB for relevant chunks
    - Prompt: template that formats question + context for the LLM
    - LLM: generates the final answer

    Args:
        vectorstore: Loaded ChromaDB vectorstore

    Returns:
        Ready-to-use RAG chain
    """
    print("\n🔗 Building RAG chain...")

    # 1. LLM — generates the final answer
    llm = get_llm()

    # 2. Retriever — searches ChromaDB for relevant chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",        # Use cosine/L2 similarity
        search_kwargs={"k": config.RETRIEVAL_TOP_K},  # Return top K chunks
    )

    # 3. Prompt Template — structures the question + context for the LLM
    prompt = PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    # 4. RetrievalQA chain — orchestrates retriever → prompt → LLM
    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",  # "stuff" = put all retrieved chunks into context
        retriever=retriever,
        return_source_documents=True,  # Return which chunks were used
        chain_type_kwargs={"prompt": prompt},
    )

    print("✅ RAG chain ready!")
    return chain


def ask_question(chain: RetrievalQA, question: str) -> Dict[str, Any]:
    """
    Ask a question using the RAG chain.

    Args:
        chain: Built RAG chain
        question: User's question string

    Returns:
        Dict with 'answer' (str) and 'sources' (list of source filenames)
    """
    print(f"\n❓ Question: {question}")
    print("🔍 Retrieving relevant documents...")

    # Run the chain — this does retrieval + LLM call
    result = chain.invoke({"query": question})

    # Extract sources from retrieved documents
    sources = []
    for doc in result.get("source_documents", []):
        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "")
        source_str = f"{source}" + (f" (page {page+1})" if page != "" else "")
        if source_str not in sources:
            sources.append(source_str)

    return {
        "answer": result["result"],
        "sources": sources,
        "source_documents": result.get("source_documents", []),
    }
