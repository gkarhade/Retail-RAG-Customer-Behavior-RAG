"""One-time setup: generate data → build documents → index into ChromaDB."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data_generator import generate_all_data
from src.document_builder import build_all_documents
from src.vector_store import build_index, get_collection_stats


def main():
    print("=" * 60)
    print("  Retail RAG — Customer Behavior Analysis Setup")
    print("=" * 60)
    start = time.time()

    print("\n[Step 1/3] Generating synthetic retail dataset...")
    generate_all_data()

    print("\n[Step 2/3] Building RAG documents from structured data...")
    docs, ids, metadatas = build_all_documents()

    print("\n[Step 3/3] Indexing documents into ChromaDB...")
    print("  (Downloading sentence-transformer model on first run — ~80MB)")
    build_index(docs, ids, metadatas)

    stats = get_collection_stats()
    elapsed = time.time() - start
    print("\n" + "=" * 60)
    print(f"  Setup complete in {elapsed:.1f}s")
    print(f"  ChromaDB collection: {stats['collection_name']}")
    print(f"  Total indexed documents: {stats['total_documents']}")
    print("=" * 60)
    print("\nRun the app with:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()
