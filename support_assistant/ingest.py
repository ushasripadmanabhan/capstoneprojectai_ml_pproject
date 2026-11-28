from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
CHROMA_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "zepto_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def load_and_chunk_documents(docs_dir: Path = DOCS_DIR) -> list[dict]:
    """Load all 8 corpus files and produce chunk records with stable chunk IDs."""
    chunks: list[dict] = []
    for doc_path in sorted(docs_dir.glob("doc_*.txt")):
        doc_id = doc_path.stem
        text = doc_path.read_text(encoding="utf-8").strip()
        if text:
            chunks.append(
                {
                    "id": f"{doc_id}_chunk_0",
                    "text": text,
                    "metadata": {"doc_id": doc_id, "source_file": doc_path.name},
                }
            )
    return chunks


def get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_or_build_collection(
    persist_dir: Path = CHROMA_DIR,
    collection_name: str = COLLECTION_NAME,
    model_name: str = EMBEDDING_MODEL_NAME,
):
    """Create/load ChromaDB collection with cosine space and index all 8 chunks if empty."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(persist_dir))
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    chunks = load_and_chunk_documents()
    if collection.count() < len(chunks):
        embedder = get_embedding_model(model_name)
        texts = [c["text"] for c in chunks]
        embeddings = embedder.encode(texts, normalize_embeddings=True).tolist()
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=texts,
            metadatas=[c["metadata"] for c in chunks],
            embeddings=embeddings,
        )

    return collection


def retrieve_top_k(query: str, k: int = 3) -> list[dict]:
    """Embed query with all-MiniLM-L6-v2 and return top-k chunks by cosine similarity."""
    collection = get_or_build_collection()
    embedder = get_embedding_model()
    query_vec = embedder.encode([query], normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_vec,
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    retrieved: list[dict] = []
    for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        retrieved.append(
            {
                "id": chunk_id,
                "doc_id": (meta or {}).get("doc_id", chunk_id.split("_chunk_")[0]),
                "text": doc_text,
                "similarity": similarity,
            }
        )
    return retrieved


if __name__ == "__main__":
    col = get_or_build_collection()
    print(
        f"Indexed {col.count()} chunks into ChromaDB collection '{COLLECTION_NAME}' at {CHROMA_DIR}")
