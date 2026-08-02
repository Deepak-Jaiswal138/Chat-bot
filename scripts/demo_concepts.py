"""
demo_concepts.py — Interactive Learning Demo

Run this to SEE all the concepts in action with detailed output!

Usage:
  python scripts/demo_concepts.py

No API key required for the embedding demo!
API key needed only for the LLM section.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np


def demo_embeddings():
    """Show how text → vectors work."""
    print("\n" + "=" * 65)
    print("📚 CONCEPT 1: EMBEDDINGS — Text as Numbers")
    print("=" * 65)
    print("""
What: Convert text into a list of numbers (vector) that captures meaning.
Why:  Computers can't understand text, but they can compare numbers!
How:  A neural network trained on text learns to map similar meanings
      to similar number sequences.
    """)

    from src.embeddings.embedder import get_embedding_model

    model = get_embedding_model()

    test_sentences = [
        "The cat sat on the mat",
        "A feline rested on a rug",
        "Python is a programming language",
        "Machine learning is fascinating",
        "The weather is nice today",
    ]

    print("Generating embeddings for 5 sentences...")
    vectors = model.embed_documents(test_sentences)

    dims = len(vectors[0])
    print(f"\n✅ Each sentence → vector of {dims} numbers")
    print(f"\nSentence: '{test_sentences[0]}'")
    print(f"Vector (first 10 of {dims}): {[round(x, 4) for x in vectors[0][:10]]}...")

    def cosine_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    print("\n📐 Similarity Matrix (higher = more similar in meaning):")
    print("-" * 65)
    header = "  " + "".join(f"[{i+1}]   " for i in range(len(test_sentences)))
    print(header)
    for i, (s1, v1) in enumerate(zip(test_sentences, vectors)):
        row = f"[{i+1}] "
        for j, (s2, v2) in enumerate(zip(test_sentences, vectors)):
            sim = cosine_sim(v1, v2)
            row += f"{sim:.3f} "
        print(row)

    print("\nSentences:")
    for i, s in enumerate(test_sentences):
        print(f"  [{i+1}] {s}")

    print("\n💡 Notice:")
    print("  - [1] vs [2] = HIGH (cat/mat vs feline/rug — same meaning!)")
    print("  - [3] vs [4] = MEDIUM (both about tech/learning)")
    print("  - [1] vs [3] = LOW (completely different topics)")
    print("  - [x] vs [x] = 1.000 (identical sentence compared to itself)")


def demo_chunking():
    """Show how text splitting works."""
    print("\n" + "=" * 65)
    print("📚 CONCEPT 2: CHUNKING — Splitting Documents")
    print("=" * 65)
    print("""
What: Divide large documents into smaller pieces (chunks).
Why:  LLMs have limited context windows. Also, smaller targeted chunks
      retrieve better than one massive document.
How:  Split by paragraph → sentence → word (tries to preserve meaning)
    """)

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    sample_text = """Artificial intelligence (AI) is intelligence demonstrated by machines.
Unlike natural intelligence displayed by animals, AI aims to create systems
that can perform tasks that typically require human intelligence.

Machine learning is a subset of AI. It focuses on systems that learn and
improve from experience without being explicitly programmed.

Deep learning is a subset of machine learning. It uses neural networks
with many layers to analyze various factors of data."""

    print(f"Original text: {len(sample_text)} characters")
    print(f"\nText preview:\n{sample_text[:200]}...\n")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=30,
    )
    chunks = splitter.split_text(sample_text)

    print(f"After splitting (chunk_size=200, overlap=30):")
    print(f"  Total chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks):
        print(f"  Chunk {i+1} ({len(chunk)} chars):")
        print(f"  '{chunk[:100]}...'")
        print()

    print("💡 Notice: chunk_overlap=30 means the last 30 chars of chunk N")
    print("   appear again at the start of chunk N+1. This preserves context!")


def demo_vector_search():
    """Show vector search conceptually."""
    print("\n" + "=" * 65)
    print("📚 CONCEPT 3: VECTOR SEARCH — Finding Similar Content")
    print("=" * 65)
    print("""
What: Store vectors in a database and find the most similar ones.
Why:  We need to find document chunks relevant to a user's question.
How:  Embed the question → find nearby vectors in the DB → return those chunks
    """)

    from src.embeddings.embedder import get_embedding_model

    model = get_embedding_model()

    # Simulate a small document database
    doc_chunks = [
        "Our refund policy allows returns within 30 days of purchase with receipt.",
        "Shipping takes 3-5 business days for standard delivery.",
        "Premium members get free shipping on all orders over $50.",
        "Customer support is available Monday through Friday, 9am to 5pm EST.",
        "All products come with a 1-year manufacturer warranty.",
    ]

    user_question = "How long do I have to return something?"

    print("📄 Document chunks in our 'database':")
    for i, chunk in enumerate(doc_chunks):
        print(f"  [{i+1}] {chunk}")

    print(f"\n❓ User question: '{user_question}'")
    print("\n🔢 Embedding question and all chunks...")

    # Embed question and docs
    question_vec = model.embed_query(user_question)
    doc_vecs = model.embed_documents(doc_chunks)

    # Calculate similarity
    def cosine_sim(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    similarities = [(cosine_sim(question_vec, dv), chunk) for dv, chunk in zip(doc_vecs, doc_chunks)]
    similarities.sort(reverse=True)

    print("\n📊 Chunks ranked by similarity to the question:")
    print("-" * 65)
    for rank, (score, chunk) in enumerate(similarities, 1):
        marker = "✅ RETRIEVED" if rank == 1 else ("  " if rank > 2 else "  (maybe)")
        print(f"  {rank}. [{score:.3f}] {marker}")
        print(f"     '{chunk[:70]}...'")

    print(f"\n💡 Chunk #1 is retrieved because it's about RETURNING items —")
    print(f"   semantically matching 'return something', even though the")
    print(f"   question doesn't say 'refund' or '30 days'!")


def demo_rag_flow():
    """Show the complete RAG flow."""
    print("\n" + "=" * 65)
    print("📚 CONCEPT 4: RAG — Complete Flow")
    print("=" * 65)
    print("""
RAG = Retrieval-Augmented Generation

STEP 1: User asks question
STEP 2: Question → embedding → search vector DB
STEP 3: Retrieve top-K similar chunks
STEP 4: Build prompt: "Answer this question using this context: [chunks]"
STEP 5: Send prompt to LLM
STEP 6: LLM generates grounded answer

This prevents hallucination because the LLM uses YOUR documents!
    """)

    print("Example prompt sent to the LLM:")
    print("-" * 65)
    print("""
  Context (retrieved from your documents):
  ---
  [Chunk 1] Our refund policy allows returns within 30 days...
  [Chunk 2] Items must be in original packaging for returns...
  ---

  Question: How long do I have to return something?

  Answer ONLY based on the context above. Do not make up information.
""")
    print("-" * 65)
    print("\n  LLM Answer: 'Based on the policy, you have 30 days to return")
    print("  items, and they must be in original packaging.'")
    print("\n✅ Grounded answer — no hallucination, uses your real documents!")


if __name__ == "__main__":
    print("🎓 RAG CHATBOT — CONCEPTS DEMONSTRATION")
    print("   This will walk you through all the core concepts!\n")

    demo_embeddings()
    demo_chunking()
    demo_vector_search()
    demo_rag_flow()

    print("\n" + "=" * 65)
    print("🎉 Demo complete! You now understand:")
    print("   ✅ Embeddings — text as meaningful numbers")
    print("   ✅ Chunking — splitting docs for better retrieval")
    print("   ✅ Vector search — finding similar content by meaning")
    print("   ✅ RAG — combining retrieval + generation")
    print("\n▶️  Next: Add docs to data/, run ingest_documents.py, then app.py!")
    print("=" * 65)
