"""
AgriGPT Backend — Direct RAG Service Proxy
"""

import os
import time
import httpx
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

RAG_BASE_URL    = os.getenv("RAG_SERVICE_URL")
if not RAG_BASE_URL:
    raise RuntimeError("RAG_SERVICE_URL is not set in .env")
RAG_TIMEOUT     = float(os.getenv("RAG_TIMEOUT", "60"))
RAG_RETRIES     = int(os.getenv("RAG_RETRIES", "3"))
RAG_RETRY_DELAY = float(os.getenv("RAG_RETRY_DELAY", "2"))

app = FastAPI(title="AgriGPT Agent")


class QueryRequest(BaseModel):
    question: str
    top_k:    int = 5
    chat_id:  Optional[str] = None   # ← was missing, caused AttributeError


class QueryResponse(BaseModel):
    answer:  str
    sources: List[str] = []


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    print(f"\n{'='*50}")
    print(f"[REQUEST] question : {request.question}")
    print(f"[REQUEST] chat_id  : {request.chat_id}")
    print(f"[REQUEST] top_k    : {request.top_k}")

    try:
        rag_url = f"{RAG_BASE_URL}/query"
        payload = {"question": request.question, "top_k": request.top_k}

        print(f"\n[RAG] Calling  : {rag_url}")
        print(f"[RAG] Payload  : {payload}")

        data = None
        for attempt in range(1, RAG_RETRIES + 1):
            with httpx.Client(timeout=RAG_TIMEOUT) as client:
                response = client.post(rag_url, json=payload)

            print(f"[RAG] Status   : {response.status_code} (attempt {attempt}/{RAG_RETRIES})")
            response.raise_for_status()

            data   = response.json()
            answer = data.get("answer", "")

            if answer and "no answer could be generated" not in answer.lower():
                break

            print(f"[RAG] Empty answer on attempt {attempt}, retrying in {RAG_RETRY_DELAY}s...")
            if attempt < RAG_RETRIES:
                time.sleep(RAG_RETRY_DELAY)

        print(f"[RAG] Raw keys : {list(data.keys())}")

        answer      = data.get("answer", "No answer returned from RAG service.")
        raw_sources = data.get("sources", [])
        tools_used  = data.get("tools_used", [])

        print(f"[RAG] tools_used   : {tools_used}")
        print(f"[RAG] sources count: {len(raw_sources)}")
        print(f"[RAG] answer       : {answer[:120]}...")

        sources = []
        for src in raw_sources:
            if isinstance(src, dict):
                filename = src.get("filename") or src.get("source") or src.get("document")
                if filename:
                    sources.append(str(filename))
            elif isinstance(src, str) and src.strip():
                sources.append(src.strip())

        sources = sorted(set(sources))
        print(f"[RAG] final sources: {sources}")
        print(f"{'='*50}\n")

        return QueryResponse(answer=answer, sources=sources)

    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="RAG service timed out. Please try again.")
    except httpx.HTTPStatusError as e:
        print(f"[RAG] ERROR: HTTP {e.response.status_code} — {e.response.text[:300]}")
        raise HTTPException(status_code=502, detail=f"RAG service returned error: {e.response.status_code}")
    except Exception as exc:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8030)
