"""
splitter.py — Text Chunking

CONCEPT: Why do we chunk/split documents?

1. LLMs have LIMITED context windows (max text they can process at once)
2. Smaller, focused chunks give BETTER retrieval results
3. We don't want to send the ENTIRE document as context — just the relevant parts

CHUNKING STRATEGY:
  - chunk_size: Max characters per chunk (e.g., 500 chars ≈ ~100 words)
  - chunk_overlap: How many characters to share between adjacent chunks
                   This prevents losing context at chunk boundaries!

Example with chunk_size=20, chunk_overlap=5:
  Original: "The quick brown fox jumps over the lazy dog"
  Chunk 1:  "The quick brown fox j"
  Chunk 2:  "fox jumps over the la"    ← "fox " is repeated (overlap)
  Chunk 3:  "the lazy dog"
"""

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.utils.config import config


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into smaller chunks for embedding and retrieval.

    RecursiveCharacterTextSplitter tries to split on:
    1. Paragraphs (\n\n)  — preferred split point
    2. Lines (\n)
    3. Sentences (. ! ?)
    4. Words (space)
    5. Characters            — last resort

    This preserves semantic meaning better than splitting at fixed positions.

    Args:
        documents: List of Document objects from the loader

    Returns:
        List of smaller Document chunks
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        # These separators are tried in order
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    print(f"\n✂️  Text Splitting Complete:")
    print(f"   Input:  {len(documents)} document(s)")
    print(f"   Output: {len(chunks)} chunk(s)")
    print(f"   Chunk size: {config.CHUNK_SIZE} chars | Overlap: {config.CHUNK_OVERLAP} chars")

    # Show a sample chunk for learning
    if chunks:
        sample = chunks[0]
        print(f"\n📋 Sample chunk (first one):")
        print(f"   Source: {sample.metadata.get('source', 'unknown')}")
        print(f"   Length: {len(sample.page_content)} chars")
        print(f"   Preview: {sample.page_content[:150]}...")

    return chunks
