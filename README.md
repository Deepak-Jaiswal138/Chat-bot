# 🤖 RAG Chatbot — Learn LLMs, Embeddings, Vectors & RAG from Scratch

> A hands-on Python project to **understand and build** a Retrieval-Augmented Generation (RAG) chatbot step by step.  
> Perfect for developers who want to go beyond using AI tools and actually **understand how they work**.

---

## 📚 Table of Contents

1. [Project Overview](#-project-overview)
2. [Core Concepts Explained](#-core-concepts-explained)
   - [What is an LLM?](#1-what-is-an-llm-large-language-model)
   - [What are Embeddings?](#2-what-are-embeddings)
   - [What is a Vector Database?](#3-what-is-a-vector-database)
   - [What is RAG?](#4-what-is-rag-retrieval-augmented-generation)
   - [How They All Connect](#5-how-they-all-connect)
3. [Project Architecture](#-project-architecture)
4. [Project Structure](#-project-structure)
5. [Tech Stack](#-tech-stack)
6. [Setup & Installation](#-setup--installation)
7. [Step-by-Step Learning Path](#-step-by-step-learning-path)
8. [Running the Project](#-running-the-project)
9. [How RAG Works — Flow Diagram](#-how-rag-works--flow-diagram)
10. [Common Interview Questions](#-common-interview-questions)
11. [Further Learning](#-further-learning)

---

## 🧭 Project Overview

This project is a **learning-first RAG Chatbot** built in Python. You will feed it your own documents (PDFs, text files, etc.), and then ask it questions. Instead of relying on the LLM's pre-trained knowledge alone, the chatbot **retrieves relevant pieces of your documents** and uses them to give accurate, grounded answers.

### What You'll Learn

| Concept | What You'll Do |
|---|---|
| **LLM** | Use a Large Language Model (like GPT or Gemini) to generate answers |
| **Embeddings** | Convert text into numerical vectors that capture meaning |
| **Vector Database** | Store and search embeddings using ChromaDB |
| **RAG** | Combine retrieval + generation for smarter, grounded answers |
| **LangChain** | Orchestrate all components using the popular AI framework |

---

## 🧠 Core Concepts Explained

### 1. What is an LLM? (Large Language Model)

An **LLM** is a massive neural network trained on billions of words of text. It learns patterns in language and can generate human-like text.

```
Input (Prompt)  →  [ LLM Neural Network ]  →  Output (Generated Text)
"What is Python?"       (GPT-4, Gemini)         "Python is a high-level..."
```

**Key characteristics:**
- Trained on internet-scale data (books, websites, code, etc.)
- Has a **context window** — it can only "see" a limited amount of text at once
- **Does NOT search the internet** or your documents by default
- Knowledge is frozen at the **training cutoff date**

**The Problem:**  
If you ask an LLM about *your specific documents*, your internal company data, or recent events — it will either make things up (**hallucinate**) or say "I don't know."

> 💡 **This is exactly why RAG was invented!**

---

### 2. What are Embeddings?

An **embedding** is a way to convert text (or any data) into a list of numbers (a **vector**) that captures its *meaning*.

```
"The cat sat on the mat"   →  [0.21, -0.54, 0.88, 0.13, ...]   (384 numbers)
"A feline rested on a rug" →  [0.19, -0.51, 0.85, 0.15, ...]   (384 numbers)
"The stock market crashed" →  [-0.78, 0.33, -0.22, 0.91, ...]  (384 numbers)
```

**Why is this useful?**  
Sentences with **similar meaning** produce vectors that are **close together** in vector space. We can measure "closeness" using **cosine similarity** or **dot product**.

```
similarity("cat sat on mat", "feline rested on rug")  = 0.97  ✅ Very similar!
similarity("cat sat on mat", "stock market crashed")  = 0.12  ❌ Very different!
```

This allows us to **search by meaning** (semantic search), not just by keyword matching.

**Embedding Models:**
- `text-embedding-ada-002` — OpenAI's embedding model
- `all-MiniLM-L6-v2` — Fast open-source model (HuggingFace), **FREE**
- `models/embedding-001` — Google's embedding model

---

### 3. What is a Vector Database?

A **vector database** is a specialized database designed to store and efficiently search **vectors (embeddings)**.

**Traditional DB:**
```sql
SELECT * FROM docs WHERE content LIKE '%Python%';   -- Keyword search
```

**Vector DB:**
```python
# Semantic search — finds similar meaning, not just keywords
results = vectordb.similarity_search("programming language for beginners", k=3)
# Returns documents about Python, JavaScript, etc. even if they don't contain
# "programming language for beginners" word-for-word!
```

**Popular Vector Databases:**

| Database | Type | Best For |
|---|---|---|
| **ChromaDB** | Local / Open-source | Learning, small projects |
| **Pinecone** | Cloud / Managed | Production apps |
| **Weaviate** | Open-source | Self-hosted production |
| **FAISS** | Library (Meta) | High performance, in-memory |
| **pgvector** | PostgreSQL extension | If you already use Postgres |

> 🎯 **We use ChromaDB** in this project — it runs locally, no signup needed!

---

### 4. What is RAG? (Retrieval-Augmented Generation)

**RAG** is a technique that enhances an LLM by giving it **relevant context retrieved from your own data** before generating a response.

**Without RAG:**
```
User: "What is our company's refund policy?"
LLM:  "I don't have information about your specific company's policies."
      (or worse, it makes something up — hallucination!)
```

**With RAG:**
```
Step 1 → Embed the user's question
Step 2 → Search vector DB for similar content from your documents
Step 3 → Retrieved: "Refunds are accepted within 30 days with receipt..."
Step 4 → Send question + retrieved context to LLM
Step 5 → LLM answers based on YOUR data: "According to your policy, refunds..."
```

**RAG solves 3 core problems:**
1. ✅ **Hallucination** — LLM answers from real documents, not guesses
2. ✅ **Knowledge cutoff** — Your documents are always current
3. ✅ **Private data** — You never need to fine-tune the LLM with your data

---

### 5. How They All Connect

```
YOUR DOCUMENTS
     │
     ▼
[ Text Splitter ]          ← Chunk documents into smaller pieces
     │
     ▼
[ Embedding Model ]        ← Convert each chunk to a vector [0.2, -0.5, 0.8...]
     │
     ▼
[ Vector Database ]        ← Store all vectors + original text
     │
═══════════════════════════════════════════════════
                 (Indexing is done once ↑)
                 (Querying happens per question ↓)
═══════════════════════════════════════════════════
     │
USER QUESTION: "What is the refund policy?"
     │
     ▼
[ Embedding Model ]        ← Embed the question too
     │
     ▼
[ Vector Database ]        ← Find top K most similar chunks
     │
     ▼
[ Retrieved Chunks ]       ← "Refunds accepted within 30 days..."
     │
     ▼
[ LLM (GPT/Gemini) ] ←─── Prompt = Question + Retrieved Chunks
     │
     ▼
FINAL ANSWER: "Based on the policy document, refunds are accepted within 30 days..."
```

---

## 🏗️ Project Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        RAG CHATBOT                              │
│                                                                 │
│  ┌──────────┐    ┌──────────────┐    ┌───────────────────────┐ │
│  │  CLI /   │───▶│  LangChain   │───▶│   Retrieval Chain     │ │
│  │Streamlit │    │  Orchestrator│    │ (Question + Context)  │ │
│  └──────────┘    └──────────────┘    └───────────────────────┘ │
│                        │                         │             │
│              ┌─────────┴─────────┐               ▼             │
│              │                   │        ┌─────────────┐      │
│        ┌─────▼──────┐    ┌───────▼────┐  │  LLM Model  │      │
│        │  Embedding │    │  ChromaDB  │  │(GPT/Gemini) │      │
│        │   Model    │    │  Vector DB │  └─────────────┘      │
│        └────────────┘    └────────────┘                        │
│                                                                 │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │              Document Ingestion Pipeline                  │  │
│  │  PDF / TXT / MD  →  Text Splitter  →  Embeddings  →  DB  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
Chat bot/
│
├── README.md                   # 📖 You are here!
│
├── requirements.txt            # All Python dependencies
├── .env.example                # Environment variables template
├── .env                        # Your API keys (DO NOT COMMIT!)
├── .gitignore
│
├── data/                       # 📂 Put your documents here
│   ├── sample.pdf
│   └── sample.txt
│
├── src/                        # 🐍 Main source code
│   ├── __init__.py
│   │
│   ├── ingestion/              # Step 1: Load & process documents
│   │   ├── __init__.py
│   │   ├── loader.py           # Load PDFs, TXT, MD files
│   │   └── splitter.py         # Split text into chunks
│   │
│   ├── embeddings/             # Step 2: Convert text to vectors
│   │   ├── __init__.py
│   │   └── embedder.py         # Embedding model wrapper
│   │
│   ├── vectorstore/            # Step 3: Store & retrieve vectors
│   │   ├── __init__.py
│   │   └── chroma_store.py     # ChromaDB operations
│   │
│   ├── llm/                    # Step 4: Language model
│   │   ├── __init__.py
│   │   └── model.py            # LLM wrapper (OpenAI/Gemini)
│   │
│   ├── rag/                    # Step 5: RAG chain (puts it all together)
│   │   ├── __init__.py
│   │   └── chain.py            # RAG pipeline
│   │
│   └── utils/
│       ├── __init__.py
│       └── config.py           # Configuration & settings
│
├── scripts/
│   ├── ingest_documents.py     # 🚀 Run this to index your documents
│   └── demo_concepts.py        # 🎓 Run this to see concepts in action
│
├── app.py                      # 💬 CLI chatbot interface
├── streamlit_app.py            # 🌐 Web UI (Streamlit)
│
├── chroma_db/                  # 🗃️ Auto-created vector database storage
│
├── notebooks/                  # 📓 Jupyter notebooks for learning
│   ├── 01_embeddings_demo.ipynb
│   ├── 02_vector_search_demo.ipynb
│   └── 03_rag_pipeline_demo.ipynb
│
└── tests/
    └── test_rag.py
```

---

## 🛠️ Tech Stack

| Tool | Purpose | Why We Use It |
|---|---|---|
| **Python 3.10+** | Programming Language | Industry standard for AI/ML |
| **LangChain** | AI Framework | Orchestrates LLM + Retrieval |
| **ChromaDB** | Vector Database | Local, easy, no setup needed |
| **OpenAI / Gemini** | LLM + Embeddings | Powerful, easy API |
| **HuggingFace** | Open-source embeddings | Free alternative |
| **Streamlit** | Web UI | Fast Python web apps |
| **PyPDF2 / pypdf** | PDF loading | Read PDF documents |
| **python-dotenv** | Environment variables | Manage API keys safely |
| **Jupyter** | Notebooks | Interactive learning |

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.10 or higher
- pip (Python package manager)
- An OpenAI API key **OR** a Google Gemini API key

### Step 1: Enter the Project Directory
```bash
cd "Gen Ai Projects/Chat bot"
```

### Step 2: Create a Virtual Environment
```bash
# Create virtual environment
python3 -m venv venv

# Activate it — macOS/Linux:
source venv/bin/activate

# Activate it — Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip3 install -r requirements.txt
```

### Step 4: Configure API Keys
```bash
# Copy the template
cp .env.example .env

# Open .env and add your keys
nano .env   # or open in any text editor
```

Your `.env` file:
```env
# Choose ONE provider (or both!)
OPENAI_API_KEY=sk-...your-key-here...
GOOGLE_API_KEY=AI...your-key-here...

# Which LLM to use: "openai" or "gemini"
LLM_PROVIDER=openai

# Model names
OPENAI_MODEL=gpt-4o-mini
GEMINI_MODEL=gemini-2.0-flash

# Embedding model (free, no API key needed!)
EMBEDDING_MODEL=all-MiniLM-L6-v2

# ChromaDB storage path
CHROMA_DB_PATH=./chroma_db
CHROMA_COLLECTION_NAME=rag_chatbot

# Number of document chunks to retrieve
RETRIEVAL_TOP_K=4
```

### Step 5: Add Your Documents
```bash
cp your-document.pdf data/
```

### Step 6: Index Your Documents
```bash
python scripts/ingest_documents.py
```

### Step 7: Start Chatting!
```bash
# CLI version
python app.py

# OR Web UI
streamlit run streamlit_app.py
```

---

## 📖 Step-by-Step Learning Path

| Stage | Topic | How |
|---|---|---|
| 🥚 Stage 1 | Embeddings | `notebooks/01_embeddings_demo.ipynb` |
| 🐣 Stage 2 | Vector Search | `notebooks/02_vector_search_demo.ipynb` |
| 🐥 Stage 3 | Full RAG Pipeline | `notebooks/03_rag_pipeline_demo.ipynb` |
| 🐔 Stage 4 | Complete Chatbot | `python app.py` |

Run `python scripts/demo_concepts.py` at any time to see all concepts live!

---

## 🚀 Running the Project

### CLI Chatbot
```bash
python app.py
```
```
🤖 RAG Chatbot Ready! (type 'quit' to exit)

You: What is the return policy?
Bot: Based on the documents, the return policy states that...
     📚 Sources: [policy.pdf, page 3]

You: quit
👋 Goodbye!
```

### Web UI
```bash
streamlit run streamlit_app.py
# Opens at http://localhost:8501
```

![RAG Chatbot Web UI](screenshot.png)

---

## 🔄 How RAG Works — Flow Diagram

```
INDEXING PHASE (Run Once — when you ingest documents)
══════════════════════════════════════════════════════

  📄 Documents
  ┌──────────┐
  │ PDF/TXT  │──▶ [Document Loader] ──▶ [Text Splitter]
  └──────────┘                                ▼
                                    ┌──────────────────┐
                                    │   Chunk 1: "..."  │
                                    │   Chunk 2: "..."  │
                                    │   Chunk 3: "..."  │
                                    └──────────────────┘
                                              ▼
                                    [Embedding Model]
                                              ▼
                                    [0.2, -0.5, 0.8...]
                                              ▼
                                    [ ChromaDB Store ]

QUERYING PHASE (Every Question)
══════════════════════════════════════════════════════

  👤 User: "What is the refund policy?"
                ▼
        [Embedding Model]
                ▼
        [0.15, -0.48, 0.79...]  ← Question as vector
                ▼
        [ChromaDB Search]       ← Find top 4 similar chunks
                ▼
        Retrieved Chunks:
        "Refunds accepted within 30 days..."
        "No refund on digital products..."
                ▼
        ┌──────────────────────────────────────────────┐
        │ FINAL PROMPT TO LLM:                         │
        │                                              │
        │ Context: [retrieved chunks here]             │
        │ Question: What is the refund policy?         │
        │ Answer based ONLY on the context above.      │
        └──────────────────────────────────────────────┘
                ▼
        [LLM: GPT-4 / Gemini]
                ▼
        🤖 "Based on the policy, refunds are
            accepted within 30 days with receipt..."
```

---

## ❓ Common Interview Questions

**Q: What is the difference between fine-tuning and RAG?**
> Fine-tuning bakes knowledge into model weights (expensive, static). RAG retrieves knowledge at runtime (cheap, always up-to-date, no retraining).

**Q: What is chunking and why does it matter?**
> Documents are split into smaller pieces because LLMs have limited context windows. Chunk size affects quality — too small loses context, too large adds noise.

**Q: What is cosine similarity?**
> A measure of how similar two vectors are, regardless of magnitude. Returns 1.0 (identical), 0 (unrelated), -1 (opposite).

**Q: What is hallucination?**
> When an LLM confidently generates incorrect information. RAG reduces this by grounding answers in retrieved source documents.

**Q: Semantic search vs keyword search?**
> Keyword search matches exact words. Semantic search matches *meaning*. "car" and "automobile" score 0 in keyword search but very high in semantic search.

**Q: What is a context window?**
> Max text an LLM can process at once. GPT-4: ~128K tokens. Gemini 1.5: ~1M tokens. RAG helps work with data that exceeds this limit.

**Q: What is LangChain?**
> A Python framework providing building blocks (chains, retrievers, loaders) to orchestrate LLMs, vector stores, and AI components.

---

## 📚 Further Learning

### Official Docs
- [LangChain](https://python.langchain.com/)
- [ChromaDB](https://docs.trychroma.com/)
- [OpenAI API](https://platform.openai.com/docs)
- [Google Gemini API](https://ai.google.dev/)

### Key Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) — Original Transformer paper
- [RAG Paper](https://arxiv.org/abs/2005.11401) — Retrieval-Augmented Generation
- [BERT](https://arxiv.org/abs/1810.04805) — Foundation for embedding models

### Courses
- [DeepLearning.AI — LangChain for LLM Development](https://learn.deeplearning.ai/)
- [HuggingFace NLP Course](https://huggingface.co/learn/nlp-course)

---

> **🎯 Goal:** By the end, you should be able to explain — from raw documents to AI answer — exactly how a RAG chatbot works and why each step matters.
