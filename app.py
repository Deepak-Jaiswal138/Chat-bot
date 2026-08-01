"""
app.py — CLI Chatbot Interface

The main entry point for the RAG Chatbot.
Run: python app.py

Make sure you've run ingest_documents.py first!
"""

import sys

from src.vectorstore.chroma_store import load_vectorstore
from src.rag.chain import build_rag_chain, ask_question


def print_banner():
    print("""
╔══════════════════════════════════════════════════════╗
║           🤖  RAG Chatbot  🤖                        ║
║      Powered by LLM + ChromaDB + Embeddings          ║
╠══════════════════════════════════════════════════════╣
║  Commands:                                           ║
║    Type your question and press Enter                ║
║    'sources' — show sources for last answer          ║
║    'quit' or 'exit' — exit the chatbot               ║
╚══════════════════════════════════════════════════════╝
    """)


def main():
    print_banner()

    # ─── Load Vector Store ─────────────────────────────────────────────────────
    vectorstore = load_vectorstore()
    if not vectorstore:
        print("\n❌ Error: No vectorstore found!")
        print("   Run this first: python scripts/ingest_documents.py")
        sys.exit(1)

    # ─── Build RAG Chain ───────────────────────────────────────────────────────
    rag_chain = build_rag_chain(vectorstore)

    print("\n✅ Chatbot ready! Ask me anything about your documents.\n")

    last_sources = []

    # ─── Chat Loop ─────────────────────────────────────────────────────────────
    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "bye", "q"]:
            print("👋 Goodbye!")
            break

        if user_input.lower() == "sources":
            if last_sources:
                print(f"📚 Sources from last answer:")
                for src in last_sources:
                    print(f"   • {src}")
            else:
                print("❓ No previous answer yet.")
            continue

        # ─── Get RAG Answer ────────────────────────────────────────────────────
        try:
            result = ask_question(rag_chain, user_input)
            print(f"\nBot: {result['answer']}")

            if result["sources"]:
                print(f"\n📚 Sources: {', '.join(result['sources'])}")
                last_sources = result["sources"]

            print()  # Blank line for readability

        except Exception as e:
            print(f"\n❌ Error: {e}")
            print("   Check your API key in .env and try again.\n")


if __name__ == "__main__":
    main()
