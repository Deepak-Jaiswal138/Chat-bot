"""
ingest_documents.py — Document Indexing Script

Run this ONCE (or whenever you add new documents) to:
  1. Load all documents from the data/ folder
  2. Split them into chunks
  3. Embed each chunk
  4. Store embeddings in ChromaDB

Usage:
  python scripts/ingest_documents.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.loader import load_all_documents
from src.ingestion.splitter import split_documents
from src.vectorstore.chroma_store import create_vectorstore


def main():
    print("=" * 60)
    print("🚀 RAG Chatbot — Document Ingestion Pipeline")
    print("=" * 60)
    print("\nThis script will:")
    print("  1. Load all documents from data/")
    print("  2. Split them into chunks")
    print("  3. Generate embeddings")
    print("  4. Store in ChromaDB\n")

    # ─── Step 1: Load Documents ────────────────────────────────────────────────
    print("STEP 1: Loading Documents")
    print("-" * 40)
    documents = load_all_documents()

    if not documents:
        print("\n❌ No documents to process. Add files to the data/ folder and try again.")
        print("   Supported formats: .pdf, .txt, .md")
        return

    # ─── Step 2: Split into Chunks ────────────────────────────────────────────
    print("\nSTEP 2: Splitting Documents into Chunks")
    print("-" * 40)
    chunks = split_documents(documents)

    # ─── Step 3 & 4: Embed and Store ─────────────────────────────────────────
    print("\nSTEP 3 & 4: Embedding Chunks and Storing in ChromaDB")
    print("-" * 40)
    vectorstore = create_vectorstore(chunks)

    print("\n" + "=" * 60)
    print("✅ INDEXING COMPLETE!")
    print("=" * 60)
    print(f"\n📊 Summary:")
    print(f"   Documents loaded:  {len(documents)}")
    print(f"   Chunks created:    {len(chunks)}")
    print(f"   Stored in:         ./chroma_db/")
    print(f"\n▶️  Now run: python app.py")


if __name__ == "__main__":
    main()
