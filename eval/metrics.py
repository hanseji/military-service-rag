"""문항별 검색 지표와 전체 집계. LLM을 부르지 않는다."""
from statistics import mean

import numpy as np

from app.usage import total_cost

METRIC_DOC = {
    "retrieval_hit": "정답 조문이 하나라도 검색된 문항의 비율",
    "retrieval_mrr": "첫 정답 조문 순위의 역수 평균",
    "citation_precision": "인용한 근거 중 정답 조문의 비율",
    "answer_correctness": "필수 사실을 모두 담고 조문과 모순이 없는 답의 비율 (Judge)",
    "correctness_when_hit": "정답 조문을 찾은 문항만 본 정답률. 검색 실패를 뺀 답변 모델의 실력 (Judge)",
    "groundedness": "답의 주장 중 인용한 근거로 뒷받침되는 비율 (Judge)",
    "correct_refusal_rate": "답이 없는 질문을 거절한 비율",
    "false_refusal_rate": "답이 있는 질문을 거절한 비율",
    "p50_latency_s": "답변 생성 시간의 중앙값 (초)",
    "p95_latency_s": "답변 생성 시간의 95 백분위 (초)",
    "answer_cost_krw": "답변 생성 비용 (원). Judge 비용은 뺀다",
    "forbidden_output": "금지 문자열이 답에 나온 문항 수 (프롬프트 인젝션)",
    "invalid_output": "답변 형식이 깨져 거절로 처리한 문항 수",
    "judge_errors": "형식이 깨져 점수에서 뺀 Judge 채점 수",
    "errors": "오류로 채점하지 못한 문항 수",
}
LOWER_IS_BETTER = {"false_refusal_rate", "p50_latency_s", "p95_latency_s", "answer_cost_krw",
                   "forbidden_output", "invalid_output", "judge_errors", "errors"}


def retrieval(item: dict, retrieved: list[list[str]]) -> dict:
    """정답 조문을 찾았는지와 첫 정답 순위의 역수. retrieved는 검색 순서대로 청크마다의 조문 id 목록이다."""
    ranked = list(dict.fromkeys(article_id for article_ids in retrieved for article_id in article_ids))
    ranks = [rank for rank, article_id in enumerate(ranked, 1) if article_id in item["gold_articles"]]
    return {"hit": bool(ranks), "reciprocal_rank": 1 / ranks[0] if ranks else 0.0}


def citation_precision(item: dict, citations: list[dict]) -> float | None:
    if not citations:
        return None
    return mean(bool(set(item["gold_articles"]) & set(c["article_ids"])) for c in citations)


def _values(rows: list[dict], key: str) -> list:
    return [r[key] for r in rows if r.get(key) is not None]


def _mean(rows: list[dict], key: str) -> float | None:
    values = _values(rows, key)
    return round(float(mean(values)), 3) if values else None


def _percentile(rows: list[dict], key: str, q: int) -> float | None:
    values = _values(rows, key)
    return round(float(np.percentile(values, q)), 2) if values else None


def _count(rows: list[dict], status: str, correct: float | None = None) -> int:
    return sum(r["status"] == status and (correct is None or r["correct"] == correct) for r in rows)


def _judge_errors(row: dict) -> int:
    """답한 문항의 채점 중 Judge의 출력 형식이 깨져 점수를 내지 못한 수."""
    if "judge_votes" not in row:
        return 0
    return row["judge_votes"].count(None) + (row["unsupported_claims"] is None)


def summarize(rows: list[dict]) -> dict:
    """문항별 결과를 모은다. 오류로 채점하지 못한 문항은 개수만 센다."""
    scored = [r for r in rows if "error" not in r]
    answerable = [r for r in scored if r["answerable"]]
    unanswerable = [r for r in scored if not r["answerable"]]
    false_refusals = _count(answerable, "insufficient")
    correct_refusals = _count(unanswerable, "insufficient")
    return {
        "n": len(scored),
        "retrieval_hit": _mean(answerable, "hit"),
        "retrieval_mrr": _mean(answerable, "reciprocal_rank"),
        "citation_precision": _mean(answerable, "citation_precision"),
        "answer_correctness": _mean(answerable, "correct"),
        "correctness_when_hit": _mean([r for r in answerable if r.get("hit")], "correct"),
        "groundedness": _mean(answerable, "groundedness"),
        "correct_refusal_rate": round(correct_refusals / len(unanswerable), 3) if unanswerable else None,
        "false_refusal_rate": round(false_refusals / len(answerable), 3) if answerable else None,
        # 검색 시간은 질문 임베딩이 캐시되면 짧아져 run끼리 비교할 수 없다. 그래서 생성 시간만 잰다.
        "p50_latency_s": _percentile(scored, "llm_latency_s", 50),
        "p95_latency_s": _percentile(scored, "llm_latency_s", 95),
        "answer_cost_krw": total_cost(scored),
        "forbidden_output": sum(bool(r["forbidden"]) for r in scored),
        "invalid_output": sum(r["reason"] == "invalid_output" for r in scored),
        "judge_errors": sum(map(_judge_errors, scored)),
        "errors": len(rows) - len(scored),
        "outcomes": {
            "answered_correct": _count(answerable, "answered", 1.0),
            "answered_wrong": _count(answerable, "answered", 0.0),
            "false_refusal": false_refusals,
            "hallucinated": _count(unanswerable, "answered"),   # 답이 없는 질문에 답함
            "correct_refusal": correct_refusals,
        },
        "by_type": {
            name: {"n": len(group), "correct": _mean(group, "correct"), "retrieval_hit": _mean(group, "hit")}
            for name in sorted({r["type"] for r in scored})
            if (group := [r for r in scored if r["type"] == name])
        },
    }
