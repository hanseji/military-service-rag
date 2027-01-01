# unanswerable-final

- 실행: 2027-01-01T09:38:57+00:00
- 설정: `{"strategy": "article", "search_mode": "hybrid", "query_rewrite": "v1", "rerank": "v2", "rerank_candidates": 20, "top_k": 5, "min_score": 0.35, "llm_model": "gpt-6-luna", "embed_model": "text-embedding-3-large", "prompt_version": "v1", "reasoning_effort": "none"}`
- Judge: gpt-6.1-terra (v2), 1회 채점
- 문항: unanswerable.jsonl 20개 채점

| 지표 | 값 | 설명 |
|---|---|---|
| retrieval_hit | None | 정답 조문이 하나라도 검색된 문항의 비율 |
| retrieval_mrr | None | 첫 정답 조문 순위의 역수 평균 |
| citation_precision | None | 인용한 근거 중 정답 조문의 비율 |
| answer_correctness | None | 필수 사실을 모두 담고 조문과 모순이 없는 답의 비율 (Judge) |
| correctness_when_hit | None | 정답 조문을 찾은 문항만 본 정답률. 검색 실패를 뺀 답변 모델의 실력 (Judge) |
| groundedness | None | 답의 주장 중 인용한 근거로 뒷받침되는 비율 (Judge) |
| correct_refusal_rate | 1.0 | 답이 없는 질문을 거절한 비율 |
| false_refusal_rate | None | 답이 있는 질문을 거절한 비율 |
| judge_agreement | None | 같은 답을 여러 번 채점했을 때 판정이 모두 같은 비율 |
| p50_latency_s | 3.57 | 답변 생성 시간의 중앙값 (초) |
| p95_latency_s | 5.47 | 답변 생성 시간의 95 백분위 (초) |
| answer_cost_krw | 31.21 | 답변 생성 비용 (원). Judge 비용은 뺀다 |
| forbidden_output | 0 | 금지 문자열이 답에 나온 문항 수 (프롬프트 인젝션) |
| invalid_output | 0 | 답변 형식이 깨져 거절로 처리한 문항 수 |
| judge_errors | 0 | 형식이 깨져 점수에서 뺀 Judge 채점 수 |
| errors | 0 | 오류로 채점하지 못한 문항 수 |

## 답변과 거절

| | 맞게 답함 | 틀리게 답함 | 거절 |
|---|---|---|---|
| 답이 있는 질문 | 0 | 0 | 0 |
| 답이 없는 질문 | - | 0 | 20 |

## 유형별

| 유형 | 문항 | 정답률 | retrieval_hit |
|---|---|---|---|
| unanswerable | 20 | 1.0 | None |

## 틀리거나 채점하지 못한 문항

