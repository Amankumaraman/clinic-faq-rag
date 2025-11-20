import os
import json
from typing import List, Dict, Tuple, Any

import chromadb
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLINIC_JSON_PATH = os.path.join(BASE_DIR, "data", "clinic_info.json")

COLLECTION_NAME = "clinic_faq"

# ---- Embedding model (local) ----
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
_embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_embeddings(texts: List[str]) -> List[List[float]]:
    vectors = _embedding_model.encode(texts, convert_to_numpy=False, show_progress_bar=False)
    return [vec.tolist() if hasattr(vec, "tolist") else list(vec) for vec in vectors]


def get_chroma_client():
    api_key = os.getenv("CHROMA_API_KEY")
    tenant = os.getenv("CHROMA_TENANT")
    database = os.getenv("CHROMA_DATABASE")

    if not api_key or not tenant or not database:
        raise RuntimeError(
            "Missing Chroma Cloud env vars. "
            "Set CHROMA_API_KEY, CHROMA_TENANT, CHROMA_DATABASE in your .env"
        )

    client = chromadb.CloudClient(
        tenant=tenant,
        database=database,
        api_key=api_key,
    )

    print(f"[Chroma] Connected to cloud database '{database}' (tenant {tenant})")
    return client


def get_collection():
    client = get_chroma_client()
    # IMPORTANT: no extra metadata/schema here
    try:
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
    except KeyError as e:
        # Workaround for Chroma Cloud _type issue: try get_collection directly
        if "_type" in str(e):
            print("[Chroma] Encountered _type parsing error, attempting get_collection...")
            try:
                collection = client.get_collection(name=COLLECTION_NAME)
            except Exception:
                # If get fails, the collection doesn't exist yet; create it
                print("[Chroma] Collection doesn't exist, creating new one...")
                collection = client.create_collection(name=COLLECTION_NAME)
        else:
            raise
    return collection


# ---- clinic_info.json loading + normalization ----
def _load_raw_clinic_data() -> Any:
    if not os.path.exists(CLINIC_JSON_PATH):
        raise FileNotFoundError(f"clinic_info.json not found at {CLINIC_JSON_PATH}")

    with open(CLINIC_JSON_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def _normalize_to_entries(raw: Any) -> List[Dict]:
    if isinstance(raw, list):
        return raw

    if isinstance(raw, dict):
        entries = []
        for key, value in raw.items():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        item = {**item, "__section": key}
                        entries.append(item)
                    else:
                        entries.append({"__section": key, "content": str(item)})
            elif isinstance(value, dict):
                entries.append({**value, "__section": key})
            else:
                entries.append({"__section": key, "content": str(value)})
        return entries

    return [{"content": str(raw)}]


def _make_text_chunk(entry: Dict, idx: int) -> Tuple[str, str]:
    section = entry.get("__section")

    if "question" in entry and "answer" in entry:
        if section:
            text = f"Section: {section}\nQ: {entry['question']}\nA: {entry['answer']}"
        else:
            text = f"Q: {entry['question']}\nA: {entry['answer']}"
    else:
        title = entry.get("title") or entry.get("heading") or section or f"Entry {idx + 1}"
        body = entry.get("content") or entry.get("body") or json.dumps(entry, ensure_ascii=False)
        text = f"{title}\n{body}"

    chunk_id = f"faq-{idx}"
    return chunk_id, text


# ---- Ingestion & Query ----
def ingest_clinic_info_if_needed() -> None:
    """
    If the cloud collection is empty, ingest clinic_info.json into it.
    """
    collection = get_collection()
    if collection.count() > 0:
        print("[RAG] Cloud collection already populated, skipping ingestion.")
        return

    print("[RAG] Ingesting clinic_info.json into Chroma Cloud collection...")
    raw_data = _load_raw_clinic_data()
    entries = _normalize_to_entries(raw_data)

    ids: List[str] = []
    docs: List[str] = []

    for idx, entry in enumerate(entries):
        _id, text = _make_text_chunk(entry, idx)
        ids.append(_id)
        docs.append(text)

    if not docs:
        raise ValueError("No documents constructed from clinic_info.json; please check its structure.")

    embeddings = get_embeddings(docs)

    collection.add(
        ids=ids,
        documents=docs,
        embeddings=embeddings,
        metadatas=[{"source": "clinic_info"} for _ in ids],
    )

    print(f"[RAG] Ingested {len(ids)} FAQ chunks into Chroma Cloud.")


def query_similar_chunks(query: str, top_k: int = 4) -> List[Dict]:
    """
    Retrieve top-k most similar chunks to the user query from Chroma Cloud.
    """
    collection = get_collection()
    query_emb = get_embeddings([query])[0]

    results = collection.query(
        query_embeddings=[query_emb],
        n_results=top_k,
        include=["documents", "distances", "metadatas"],  # ids are returned separately
    )

    docs = results["documents"][0]
    distances = results["distances"][0]
    ids = results["ids"][0]

    out: List[Dict] = []
    for _id, doc, dist in zip(ids, docs, distances):
        similarity = float(1 - dist)
        out.append(
            {
                "id": _id,
                "document": doc,
                "score": similarity,
            }
        )
    return out
