"""ChromaDB vector store management with sentence-transformer embeddings."""

from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from tqdm import tqdm

BASE_DIR = Path(__file__).parent.parent
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION_NAME = "retail_rag"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
BATCH_SIZE = 100


def _get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )


def get_chroma_client():
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_PATH))


def get_collection(client=None, create_if_missing=True):
    if client is None:
        client = get_chroma_client()
    ef = _get_embedding_function()
    if create_if_missing:
        return client.get_or_create_collection(
            name=COLLECTION_NAME,
            embedding_function=ef,
            metadata={"hnsw:space": "cosine"},
        )
    return client.get_collection(name=COLLECTION_NAME, embedding_function=ef)


def build_index(docs, ids, metadatas):
    print(f"Initializing ChromaDB at {CHROMA_PATH}...")
    client = get_chroma_client()

    try:
        client.delete_collection(COLLECTION_NAME)
        print("  Cleared existing collection.")
    except Exception:
        pass

    collection = get_collection(client)
    print(f"Indexing {len(docs)} documents into '{COLLECTION_NAME}'...")

    for start in tqdm(range(0, len(docs), BATCH_SIZE), desc="Indexing batches"):
        end = min(start + BATCH_SIZE, len(docs))
        batch_docs = docs[start:end]
        batch_ids = ids[start:end]
        batch_metas = metadatas[start:end]

        clean_metas = []
        for m in batch_metas:
            clean = {}
            for k, v in m.items():
                if v is None:
                    clean[k] = ""
                elif isinstance(v, bool):
                    clean[k] = str(v)
                else:
                    clean[k] = v
            clean_metas.append(clean)

        collection.add(
            documents=batch_docs,
            ids=batch_ids,
            metadatas=clean_metas,
        )

    print(f"Index built successfully. Total documents: {collection.count()}")
    return collection


def query_collection(query_text, doc_type=None, n_results=5, where=None):
    client = get_chroma_client()
    collection = get_collection(client, create_if_missing=False)

    where_clause = where or {}
    if doc_type:
        if where_clause:
            where_clause = {"$and": [{"doc_type": {"$eq": doc_type}}, where_clause]}
        else:
            where_clause = {"doc_type": {"$eq": doc_type}}

    kwargs = {
        "query_texts": [query_text],
        "n_results": min(n_results, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if where_clause:
        kwargs["where"] = where_clause

    results = collection.query(**kwargs)
    items = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        items.append({
            "text": doc,
            "metadata": meta,
            "relevance_score": round(1 - dist, 4),
        })
    return items


def get_collection_stats():
    try:
        client = get_chroma_client()
        collection = get_collection(client, create_if_missing=False)
        count = collection.count()
        return {"total_documents": count, "collection_name": COLLECTION_NAME, "status": "ready"}
    except Exception as e:
        return {"total_documents": 0, "collection_name": COLLECTION_NAME, "status": f"error: {e}"}


if __name__ == "__main__":
    stats = get_collection_stats()
    print(f"Collection stats: {stats}")
