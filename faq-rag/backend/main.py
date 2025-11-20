from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from models import AskFAQRequest, AskFAQResponse, Source
from rag import FAQRAG

app = FastAPI(
    title="Clinic FAQ Agent (RAG + Groq)",
    version="1.0.0",
    description="Conversational FAQ agent using Retrieval-Augmented Generation with Groq."
)

# Allow all origins for simplicity (change in prod)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global FAQ RAG instance
faq_rag = FAQRAG()

# Simple in-memory context buffer for bonus continuity
SESSION_CONTEXT: dict[str, str] = {}


@app.get("/", tags=["health"])
async def health_check():
    return {"status": "ok", "message": "FAQ RAG service running"}


@app.post("/api/ask-faq", response_model=AskFAQResponse, tags=["faq"])
async def ask_faq(payload: AskFAQRequest):
    """
    Core endpoint required by the assessment:
    - Input: user question (+ optional session_id)
    - Output: LLM-based answer grounded in retrieved clinic context
    - Bonus: simple context continuity via session_id
    """
    prev_ctx = None

    if payload.session_id:
        prev_ctx = SESSION_CONTEXT.get(payload.session_id)

    answer, retrieved = faq_rag.answer(
        question=payload.question,
        previous_context=prev_ctx,
        top_k=4,
    )

    # Update simple context for continuity (bonus)
    if payload.session_id:
        history = SESSION_CONTEXT.get(payload.session_id, "")
        history += f"\nQ: {payload.question}\nA: {answer}\n"
        SESSION_CONTEXT[payload.session_id] = history

    sources = [
        Source(
            id=item["id"],
            score=item["score"],
            snippet=item["document"][:300],
        )
        for item in retrieved
    ]

    return AskFAQResponse(
        answer=answer,
        sources=sources,
    )


# For local run: `cd backend && uvicorn main:app --reload`
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
