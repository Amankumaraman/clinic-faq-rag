import os
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from groq import Groq

from vector_store import ingest_clinic_info_if_needed, query_similar_chunks

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama3-8b-8192")

if not GROQ_API_KEY:
    raise RuntimeError("GROQ_API_KEY not set. Please configure your .env file.")

_client = Groq(api_key=GROQ_API_KEY)


def _generate_answer_with_groq(question: str, context: str) -> str:
    """
    Call Groq LLM and force it to answer strictly from context.
    Context consists of multiple FAQ entries in the form 'Q: ... A: ...'.
    The model must first pick the FAQ whose question best matches the user's question,
    then answer using ONLY that FAQ's answer.
    If no FAQ clearly matches, it must say it doesn't know.
    """
    system_prompt = (
        "You are a helpful assistant for a medical clinic.\n\n"
        "You are given a block of clinic FAQ entries in the format:\n"
        "Q: <question text>\n"
        "A: <answer text>\n\n"
        "INSTRUCTIONS (follow strictly):\n"
        "1) First, look through all the FAQ entries in the context.\n"
        "2) Identify the SINGLE FAQ whose question (the line starting with 'Q:') "
        "best matches the user's question.\n"
        "3) Respond using ONLY that FAQ's answer (the line starting with 'A:').\n"
        "4) Ignore other FAQ entries even if they mention similar terms like 'Main Street'.\n"
        "5) If none of the FAQ questions are clearly relevant, reply exactly with:\n"
        "   \"I don't know based on the clinic information I have.\"\n"
        "6) Do NOT guess or invent any new information.\n"
    )

    user_prompt = (
        f"Clinic FAQ context:\n{context}\n\n"
        f"User question: {question}\n\n"
        "Now follow the instructions strictly and answer."
    )

    resp = _client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    raw_answer = resp.choices[0].message.content.strip()
    cleaned = raw_answer.strip()
    if cleaned.lower().startswith("a:"):
        cleaned = cleaned[2:].strip()
    elif cleaned.lower().startswith("a -"):
        cleaned = cleaned[3:].strip()
    return cleaned



class FAQRAG:
    """
    High-level RAG wrapper:
    - Ensures clinic_info.json is ingested into ChromaDB
    - Retrieves relevant chunks
    - Calls Groq LLM with retrieved context
    """

    def __init__(self):
        ingest_clinic_info_if_needed()

    def answer(
        self,
        question: str,
        previous_context: Optional[str] = None,
        top_k: int = 4,
    ) -> Tuple[str, List[dict]]:
        # 1) Retrieve similar chunks from vector store
        retrieved = query_similar_chunks(question, top_k=top_k)

        # 2) Build combined context
        context_parts: List[str] = []
        for item in retrieved:
            context_parts.append(item["document"])

        if previous_context:
            context_parts.append("\nPrevious conversation:\n" + previous_context)

        full_context = "\n\n---\n\n".join(context_parts)

        # 3) Generate grounded answer from Groq
        answer = _generate_answer_with_groq(question, full_context)

        return answer, retrieved
