"""
test_rag.py — Unit Tests

Run: pytest tests/
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import numpy as np


class TestEmbeddings:
    """Tests for the embedding module."""

    def test_embedding_produces_vector(self):
        """Embedding a sentence returns a non-empty list of floats."""
        from src.embeddings.embedder import get_embedding_model
        model = get_embedding_model()
        vector = model.embed_query("Hello world")
        assert isinstance(vector, list)
        assert len(vector) > 0
        assert all(isinstance(x, float) for x in vector)

    def test_similar_sentences_have_high_similarity(self):
        """Semantically similar sentences should have cosine similarity > 0.8."""
        from src.embeddings.embedder import get_embedding_model
        model = get_embedding_model()

        v1 = np.array(model.embed_query("The cat sat on the mat"))
        v2 = np.array(model.embed_query("A feline rested on a rug"))

        cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        assert cos_sim > 0.8, f"Expected similarity > 0.8, got {cos_sim:.3f}"

    def test_different_sentences_have_low_similarity(self):
        """Semantically different sentences should have cosine similarity < 0.5."""
        from src.embeddings.embedder import get_embedding_model
        model = get_embedding_model()

        v1 = np.array(model.embed_query("The cat sat on the mat"))
        v2 = np.array(model.embed_query("The stock market crashed today"))

        cos_sim = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
        assert cos_sim < 0.5, f"Expected similarity < 0.5, got {cos_sim:.3f}"


class TestChunking:
    """Tests for the text splitter."""

    def test_chunking_splits_long_text(self):
        """Long text should be split into multiple chunks."""
        from langchain_core.documents import Document
        from src.ingestion.splitter import split_documents

        long_text = "This is a test sentence. " * 100  # ~2500 chars
        docs = [Document(page_content=long_text, metadata={"source": "test"})]
        chunks = split_documents(docs)
        assert len(chunks) > 1, "Long text should produce multiple chunks"

    def test_chunks_respect_size_limit(self):
        """Each chunk should not significantly exceed chunk_size."""
        from langchain_core.documents import Document
        from src.ingestion.splitter import split_documents
        from src.utils.config import config

        long_text = "Word " * 500
        docs = [Document(page_content=long_text, metadata={"source": "test"})]
        chunks = split_documents(docs)

        # Allow 20% tolerance for overlap
        max_allowed = config.CHUNK_SIZE * 1.2
        for chunk in chunks:
            assert len(chunk.page_content) <= max_allowed, \
                f"Chunk too large: {len(chunk.page_content)} > {max_allowed}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
