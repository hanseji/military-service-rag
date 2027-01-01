"""질의 API. 사용법: uvicorn app.main:app"""
import json
import unicodedata
from contextlib import asynccontextmanager
from functools import cache
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app import config, trace
from app.index import tokenize
from app.llm import embedding_cache
from app.rag import RAG


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_rag()   # 색인에 문제가 있으면 첫 요청이 아니라 서버를 켤 때 실패하게 한다
    # 처음 쓸 때 읽느라 몇 초 걸리는 것들을 미리 읽어 첫 요청이 늦지 않게 한다
    tokenize("병역")
    embedding_cache()
    yield


app = FastAPI(title="병역 법령 RAG QA", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=500, examples=["보충역 산업기능요원의 복무기간은?"])
    top_k: int = Field(config.TOP_K, ge=1, le=10)

    @field_validator("question", mode="before")
    @classmethod
    def clean_text(cls, value):
        """깨진 이모지와 앞뒤 공백을 지우고, 자모가 분리된 한글(맥에서 복사한 글)을 합친다."""
        if not isinstance(value, str):
            return value
        return unicodedata.normalize("NFC", value.encode("utf-8", "ignore").decode("utf-8")).strip()


class Citation(BaseModel):
    n: int                 # 답변 본문의 [n]과 같은 번호
    label: str             # 예: 병역법 제39조(전문연구요원 및 산업기능요원의 복무)
    article_ids: list[str]
    text: str              # 근거 원문


class QueryResponse(BaseModel):
    trace_id: str          # data/traces의 기록과 연결하는 ID
    status: Literal["answered", "insufficient"]
    answer: str
    citations: list[Citation]
    # 거절한 이유: low_retrieval_score | no_valid_citation | invalid_output | generation_failed | None(모델이 판단)
    reason: str | None
    fallbacks: list[str]   # app/rag.py 맨 위 설명 참고
    usage: dict


@cache
def get_rag() -> RAG:
    return RAG()


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    result = await get_rag().aanswer(req.question, top_k=req.top_k)
    return {**result, "trace_id": trace.record(result, "query")}


@app.post("/query/stream")
async def query_stream(req: QueryRequest):
    """Server-Sent Events로 retrieved, delta(여러 번), done을 차례로 보낸다. done에는 /query와 같은 응답이 들어 있다."""
    async def events():
        async for event in get_rag().astream(req.question, top_k=req.top_k):
            if event["type"] == "done":
                trace_id = trace.record(event, "query/stream")
                event = {"type": "done", **QueryResponse(**event, trace_id=trace_id).model_dump()}
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


@app.get("/health")
def health():
    return {"ok": True}
