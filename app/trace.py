"""API 서버가 처리한 요청마다 data/traces/날짜.jsonl에 한 줄을 남긴다. 집계는 app/trace_report.py가 한다."""
import uuid
from datetime import datetime

from app import config
from app.jsonl import append_jsonl

LOGGED_CONFIG = ("strategy", "search_mode", "query_rewrite", "top_k", "llm_model", "prompt_version")


def record(result: dict, endpoint: str) -> str:
    """RAG 결과를 저장하고 trace_id를 돌려준다."""
    trace_id = uuid.uuid4().hex[:16]
    now = datetime.now().astimezone()
    retrieved = result["retrieved"]
    row = {
        "ts": now.isoformat(timespec="seconds"),
        "trace_id": trace_id,
        "endpoint": endpoint,
        **{k: result[k] for k in ("question", "search_text", "status", "reason", "fallbacks")},
        "rejected_answer": result.get("rejected_answer"),   # 인용이 없어 내보내지 않은 답
        "top1_score": retrieved[0]["score"] if retrieved else None,
        "retrieved": [[r["chunk_id"], r["score"]] for r in retrieved],
        "cited": [c["n"] for c in result["citations"]],
        **result["usage"],
        **{k: result["config"][k] for k in LOGGED_CONFIG},
    }
    append_jsonl(config.TRACE_DIR / f"{now:%Y-%m-%d}.jsonl", [row])
    return trace_id
