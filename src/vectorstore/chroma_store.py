"""
chroma_store.py — Vector Database (ChromaDB)

CONCEPT: A vector database stores embeddings and enables fast similarity search.

Traditional DB lookup:  "WHERE content LIKE '%refund%'"  → exact keyword match
Vector DB lookup:       "Find chunks similar to [0.15, -0.48, 0.79...]" → semantic match

ChromaDB persists data to disk, so your indexed documents survive restarts.
"""

from typing import List, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.utils.config import config
from src.embeddings.embedder import get_embedding_model


def create_vectorstore(chunks: List[Document]) -> Chroma:
    """
    Index document chunks into ChromaDB.
    This is the INDEXING PHASE — done once when you ingest documents.

    Under the hood:
    1. Each chunk's text is embedded → vector
    2. (vector, text, metadata) stored in ChromaDB on disk

    Args:
        chunks: List of Document chunks from the text splitter

    Returns:
        ChromaDB vectorstore ready for querying
    """
    print(f"\n🗃️  Indexing {len(chunks)} chunks into ChromaDB...")
    print(f"   Storage path: {config.CHROMA_DB_PATH}")
    print(f"   Collection: {config.CHROMA_COLLECTION_NAME}")

    embedding_model = get_embedding_model()

    # Chroma.from_documents() does:
    #   1. Embeds all chunks
    #   2. Stores (embedding, text, metadata) in ChromaDB
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=config.CHROMA_DB_PATH,
        collection_name=config.CHROMA_COLLECTION_NAME,
    )

    print(f"✅ Successfully indexed {len(chunks)} chunks!")
    return vectorstore


def load_vectorstore() -> Optional[Chroma]:
    """
    Load an existing ChromaDB vectorstore from disk.
    This is used during QUERYING — after documents have been indexed.

    Returns:
        ChromaDB vectorstore, or None if not yet created
    """
    import os
    if not os.path.exists(config.CHROMA_DB_PATH):
        print("⚠️  No vectorstore found. Run 'python scripts/ingest_documents.py' first!")
        return None

    print(f"📂 Loading vectorstore from: {config.CHROMA_DB_PATH}")
    embedding_model = get_embedding_model()

    vectorstore = Chroma(
        persist_directory=config.CHROMA_DB_PATH,
        embedding_function=embedding_model,
        collection_name=config.CHROMA_COLLECTION_NAME,
    )

    count = vectorstore._collection.count()
    print(f"✅ Vectorstore loaded — {count} chunks available for retrieval")
    return vectorstore


def demonstrate_vector_search(vectorstore: Chroma):
    """
    LEARNING TOOL: Shows how vector similarity search works.
    """
    print("\n" + "=" * 60)
    print("🎓 VECTOR SEARCH DEMONSTRATION")
    print("=" * 60)

    test_query = "what is the main topic discussed?"
    print(f"\n🔍 Searching for: '{test_query}'")
    print("   (This searches by MEANING, not exact keywords)")

    # similarity_search_with_score returns (Document, score) tuples
    results = vectorstore.similarity_search_with_score(test_query, k=3)

    print(f"\n📋 Top {len(results)} most similar chunks found:")
    print("-" * 60)

    for i, (doc, score) in enumerate(results, 1):
        # Chroma returns L2 distance — lower is MORE similar
        # Convert to similarity percentage for clarity
        similarity_pct = max(0, (1 - score) * 100)
        source = doc.metadata.get("source", "unknown")
        print(f"\n  [{i}] Similarity: {similarity_pct:.1f}%")
        print(f"      Source: {source}")
        print(f"      Text: {doc.page_content[:200]}...")
