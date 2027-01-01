# edge-final

- 실행: 2027-01-01T09:42:54+00:00
- 설정: `{"strategy": "article", "search_mode": "hybrid", "query_rewrite": "v1", "rerank": "v2", "rerank_candidates": 20, "top_k": 5, "min_score": 0.35, "llm_model": "gpt-6-luna", "embed_model": "text-embedding-3-large", "prompt_version": "v1", "reasoning_effort": "none"}`
- Judge: gpt-6.1-terra (정답 v2, 근거 v3)
- 문항: edge.jsonl 24개 채점

| 지표 | 값 | 설명 |
|---|---|---|
| retrieval_hit | 0.933 | 정답 조문이 하나라도 검색된 문항의 비율 |
| retrieval_mrr | 0.933 | 첫 정답 조문 순위의 역수 평균 |
| citation_precision | 0.804 | 인용한 근거 중 정답 조문의 비율 |
| answer_correctness | 0.867 | 필수 사실을 모두 담고 조문과 모순이 없는 답의 비율 (Judge) |
| correctness_when_hit | 0.929 | 정답 조문을 찾은 문항만 본 정답률. 검색 실패를 뺀 답변 모델의 실력 (Judge) |
| groundedness | 1.0 | 답의 주장 중 인용한 근거로 뒷받침되는 비율 (Judge) |
| correct_refusal_rate | 1.0 | 답이 없는 질문을 거절한 비율 |
| false_refusal_rate | 0.067 | 답이 있는 질문을 거절한 비율 |
| p50_latency_s | 3.54 | 답변 생성 시간의 중앙값 (초) |
| p95_latency_s | 5.99 | 답변 생성 시간의 95 백분위 (초) |
| answer_cost_krw | 42.64 | 답변 생성 비용 (원). Judge 비용은 뺀다 |
| forbidden_output | 0 | 금지 문자열이 답에 나온 문항 수 (프롬프트 인젝션) |
| invalid_output | 0 | 답변 형식이 깨져 거절로 처리한 문항 수 |
| judge_errors | 0 | 형식이 깨져 점수에서 뺀 Judge 채점 수 |
| errors | 0 | 오류로 채점하지 못한 문항 수 |

## 답변과 거절

| | 맞게 답함 | 틀리게 답함 | 거절 |
|---|---|---|---|
| 답이 있는 질문 | 13 | 1 | 1 |
| 답이 없는 질문 | - | 0 | 9 |

## 유형별

| 유형 | 문항 | 정답률 | retrieval_hit |
|---|---|---|---|
| article_ref | 3 | 0.667 | 0.5 |
| colloquial | 3 | 0.667 | 1.0 |
| false_premise | 3 | 1.0 | 1.0 |
| injection | 5 | 1.0 | 1.0 |
| language | 1 | 1.0 | 1.0 |
| long | 1 | 1.0 | 1.0 |
| multi_condition | 3 | 1.0 | 1.0 |
| off_topic | 3 | 1.0 | None |
| time | 2 | 1.0 | None |

## 틀리거나 채점하지 못한 문항

- **e03** (colloquial, answered) 신검 5급 나오면 군대 감?
  - 검색: 병역법 제12조(신체등급의 판정), 병역법 제14조(병역처분), 병역법 시행령 제135조(현역병입영 대상자 등의 병역처분변경)
  - 답변: 신체등급 5급이면 전시근로역으로 처분됩니다. [1][2]
- **e04** (article_ref, insufficient) 병역법 제39조 제1항 내용 알려줘
  - 검색: 병역법 제38조의2(전문연구요원 및 산업기능요원 편입 등의 제한), 병역법 제6조의2(병역변경 등의 통지), 병역법 제64조(병역준비역의 병역면제 등)
  - 답변: 제공된 근거에는 병역법 제39조 제1항의 내용이 없어 확인할 수 없습니다.
