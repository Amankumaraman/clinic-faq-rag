# Medical Clinic FAQ Agent (RAG) – Option 2

This project implements **Option 2 — FAQ System (RAG)** from the Medical Appointment Scheduling Assessment.

It provides a **conversational FAQ backend** that answers clinic-related questions using:

- **FastAPI** for the API
- **ChromaDB (Cloud)** as the vector database
- **SentenceTransformers** for embeddings
- **Groq** LLM for grounded answer generation

The agent:

- Ingests `clinic_info.json` into a vector database
- Exposes `/api/ask-faq` to answer FAQ queries
- Ensures answers are **grounded in retrieved context** (no hallucinations)
- Supports simple context continuity via `session_id` (e.g. “what about parking?”)

---

## 1. Project Structure

```

faq-rag/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   └── clinic_info.json
└── backend/
├── main.py
├── models.py
├── vector_store.py
└── rag.py

````

---

## 2. Tech Stack

- **Language:** Python 3.10+
- **Framework:** FastAPI
- **LLM Provider:** Groq
- **Vector Database:** ChromaDB Cloud
- **Embeddings:** SentenceTransformers (`all-MiniLM-L6-v2`)
- **Environment:** python-dotenv

---

## 3. Setup Instructions

### 3.1 Install dependencies

```bash
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
````

### 3.2 Environment variables

Create `.env`:

```
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=llama-3.1-8b-instant

CHROMA_API_KEY=your_chroma_api_key
CHROMA_TENANT=your_tenant_id
CHROMA_DATABASE=clinic_faq

EMBEDDING_MODEL_NAME=all-MiniLM-L6-v2
```

### 3.3 Clinic FAQ data

Place file at:

```
/data/clinic_info.json
```

Example format:

```json
[
  {
    "question": "Where is the clinic located?",
    "answer": "The clinic is located at 123 Main Street, Springfield..."
  }
]
```

---

## 4. Running the Application

```bash
cd backend
uvicorn main:app --reload
```

Docs available at:

```
http://127.0.0.1:8000/docs
```

Startup logs should show:

```
[Chroma] Connected to cloud database...
[RAG] Ingested 6 FAQ chunks...
```

---

## 5. API Specification

### POST `/api/ask-faq`

**Request:**

```json
{
  "question": "Which insurance providers do you accept?",
  "session_id": "user-123"
}
```

**Response:**

```json
{
  "answer": "We accept most major insurance providers...",
  "sources": [
    {
      "id": "faq-3",
      "score": 0.74,
      "snippet": "Q: Which insurance providers do you accept?... "
    }
  ]
}
```

---

## 6. RAG Pipeline

### 1) Ingestion

* Loads `clinic_info.json`
* Normalizes into FAQ chunks (`Q:`/`A:`)
* Embeds via SentenceTransformers
* Stores into **Chroma Cloud collection**

### 2) Retrieval

* Embeds user question
* Chroma returns top-k similar FAQ entries

### 3) Generation

* A strict Groq system prompt:

  * Uses only relevant FAQ answer
  * No hallucinations
  * If unknown → `"I don't know based on the clinic information I have."`

### 4) Context Continuity (Bonus)

* Stores prior Q&A for each `session_id`
* Enables follow-up questions like:

  * Q1: “Where is the clinic?”
  * Q2: “What about parking?”

---

## 7. Sample Interactions

### Example 1 — Insurance Providers

**Request:**

```json
{
  "question": "Which insurance providers do you accept?",
  "session_id": "demo-1"
}
```

**Response:**

```json
{
  "answer": "We accept most major insurance providers...",
  "sources": [
    { "id": "faq-3", "score": 0.74 }
  ]
}
```

---

### Example 2 — Clinic Location

**Request:**

```json
{
  "question": "Where is the clinic located?",
  "session_id": "demo-2"
}
```

**Response:**

```json
{
  "answer": "The clinic is located at 123 Main Street...",
  "sources": [
    { "id": "faq-0", "score": 0.71 }
  ]
}
```

---

### Example 3 — Unknown Question (No Hallucination)

**Request:**

```json
{
  "question": "Do you offer cosmetic surgery?",
  "session_id": "demo-3"
}
```

**Response:**

```json
{
  "answer": "I don't know based on the clinic information I have.",
  "sources": [...]
}
```