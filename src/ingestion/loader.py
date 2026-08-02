"""
loader.py — Document Loading

CONCEPT: Before we can search our documents, we need to LOAD them.
LangChain provides "Document Loaders" for different file types.
Each loader returns a list of Document objects with:
  - page_content: the actual text
  - metadata: info like filename, page number, etc.
"""

import os
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_community.document_loaders import (
    PyPDFLoader,          # For PDF files
    TextLoader,           # For .txt files
    DirectoryLoader,      # Load all files in a directory
    UnstructuredMarkdownLoader,  # For .md files
)

from src.utils.config import config


def load_document(file_path: str) -> List[Document]:
    """
    Load a single document based on its file extension.

    Args:
        file_path: Path to the file

    Returns:
        List of Document objects (one per page for PDFs, one for text files)
    """
    path = Path(file_path)
    extension = path.suffix.lower()

    print(f"📄 Loading: {path.name}")

    if extension == ".pdf":
        # PDFLoader splits by page automatically
        loader = PyPDFLoader(file_path)

    elif extension in [".txt"]:
        loader = TextLoader(file_path, encoding="utf-8")

    elif extension in [".md", ".markdown"]:
        loader = UnstructuredMarkdownLoader(file_path)

    else:
        raise ValueError(f"Unsupported file type: {extension}. Supported: .pdf, .txt, .md")

    documents = loader.load()
    print(f"   ✅ Loaded {len(documents)} page(s)/section(s)")
    return documents


def load_all_documents(data_dir: str = None) -> List[Document]:
    """
    Load ALL documents from the data directory.

    Args:
        data_dir: Path to directory containing documents

    Returns:
        Combined list of all Document objects
    """
    data_dir = data_dir or config.DATA_DIR
    all_documents = []

    if not os.path.exists(data_dir):
        print(f"⚠️  Data directory not found: {data_dir}")
        return []

    # Find all supported files
    supported_extensions = [".pdf", ".txt", ".md", ".markdown"]
    files = []
    for ext in supported_extensions:
        files.extend(Path(data_dir).glob(f"**/*{ext}"))

    if not files:
        print(f"⚠️  No documents found in {data_dir}")
        print("    Add some .pdf, .txt, or .md files to the data/ folder!")
        return []

    print(f"\n📂 Found {len(files)} document(s) in {data_dir}/")
    for file in files:
        docs = load_document(str(file))
        all_documents.extend(docs)

    print(f"\n✅ Total loaded: {len(all_documents)} document sections")
    return all_documents
