"""
embedder.py — Text Embeddings

CONCEPT: Embeddings convert text into vectors (lists of numbers).
  "Hello world"  →  [0.21, -0.54, 0.88, 0.13, ...]  (384 numbers)

The key insight: texts with SIMILAR MEANING produce SIMILAR vectors.
This is what enables "semantic search" — searching by meaning, not keywords.

We use HuggingFace's sentence-transformers library with a FREE local model:
  - Model: all-MiniLM-L6-v2
  - Dimensions: 384 numbers per vector
  - Runs 100% locally — no API key needed!
  - Fast and good quality for most use cases
"""

from langchain_huggingface import HuggingFaceEmbeddings
from src.utils.config import config


def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Load and return the embedding model.

    This downloads the model on first run (~80MB).
    Subsequent runs use the cached version.

    Returns:
        HuggingFaceEmbeddings model ready to use
    """
    print(f"\n🔢 Loading embedding model: {config.EMBEDDING_MODEL}")
    print("   (First run downloads ~80MB — cached after that)")

    embeddings = HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},  # Use "cuda" if you have a GPU!
        encode_kwargs={"normalize_embeddings": True},  # Normalize for cosine similarity
    )

    print("   ✅ Embedding model ready!")
    return embeddings


def demonstrate_embeddings():
    """
    LEARNING TOOL: Shows how embeddings work in practice.
    Run this to see vectors and similarity scores!
    """
    import numpy as np

    print("\n" + "=" * 60)
    print("🎓 EMBEDDING DEMONSTRATION")
    print("=" * 60)

    model = get_embedding_model()

    sentences = [
        "The cat sat on the mat",
        "A feline rested on a rug",       # Similar meaning to above
        "Python is a programming language",
        "I love machine learning",
        "The stock market crashed today",   # Very different
    ]

    print("\n📊 Generating embeddings for sample sentences...")
    vectors = model.embed_documents(sentences)

    print(f"\n✅ Each sentence → vector of {len(vectors[0])} numbers")
    print(f"   Example: '{sentences[0]}'")
    print(f"   Vector (first 8 numbers): {[round(x, 3) for x in vectors[0][:8]]}...")

    # Calculate cosine similarity between sentence pairs
    print("\n📐 Cosine Similarity Scores (1.0 = identical, 0.0 = unrelated):")
    print("-" * 60)

    def cosine_similarity(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    pairs = [
        (0, 1, "cat/mat  vs  feline/rug   (same meaning, different words)"),
        (0, 2, "cat/mat  vs  Python        (very different topics)"),
        (2, 3, "Python   vs  ML            (related topics)"),
        (0, 4, "cat/mat  vs  stock market  (completely unrelated)"),
    ]

    for i, j, description in pairs:
        score = cosine_similarity(vectors[i], vectors[j])
        bar = "█" * int(score * 20)
        print(f"  {score:.3f} |{bar:<20}| {description}")

    print("\n💡 Key insight: Similar MEANINGS → Similar NUMBERS → High similarity score!")
