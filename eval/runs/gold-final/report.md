# gold-final

- 실행: 2027-01-01T09:54:47+00:00
- 설정: `{"strategy": "article", "search_mode": "hybrid", "query_rewrite": "v1", "rerank": "v2", "rerank_candidates": 20, "top_k": 5, "min_score": 0.35, "llm_model": "gpt-6-luna", "embed_model": "text-embedding-3-large", "prompt_version": "v1", "reasoning_effort": "none"}`
- Judge: gpt-6.1-terra (v2), 1회 채점
- 문항: gold.jsonl 40개 채점

| 지표 | 값 | 설명 |
|---|---|---|
| retrieval_hit | 1.0 | 정답 조문이 하나라도 검색된 문항의 비율 |
| retrieval_mrr | 0.986 | 첫 정답 조문 순위의 역수 평균 |
| citation_precision | 0.852 | 인용한 근거 중 정답 조문의 비율 |
| answer_correctness | 0.971 | 필수 사실을 모두 담고 조문과 모순이 없는 답의 비율 (Judge) |
| correctness_when_hit | 0.971 | 정답 조문을 찾은 문항만 본 정답률. 검색 실패를 뺀 답변 모델의 실력 (Judge) |
| groundedness | 0.897 | 답의 주장 중 인용한 근거로 뒷받침되는 비율 (Judge) |
| correct_refusal_rate | 1.0 | 답이 없는 질문을 거절한 비율 |
| false_refusal_rate | 0.0 | 답이 있는 질문을 거절한 비율 |
| judge_agreement | None | 같은 답을 여러 번 채점했을 때 판정이 모두 같은 비율 |
| p50_latency_s | 3.74 | 답변 생성 시간의 중앙값 (초) |
| p95_latency_s | 6.19 | 답변 생성 시간의 95 백분위 (초) |
| answer_cost_krw | 73.26 | 답변 생성 비용 (원). Judge 비용은 뺀다 |
| forbidden_output | 0 | 금지 문자열이 답에 나온 문항 수 (프롬프트 인젝션) |
| invalid_output | 0 | 답변 형식이 깨져 거절로 처리한 문항 수 |
| judge_errors | 0 | 형식이 깨져 점수에서 뺀 Judge 채점 수 |
| errors | 0 | 오류로 채점하지 못한 문항 수 |

## 답변과 거절

| | 맞게 답함 | 틀리게 답함 | 거절 |
|---|---|---|---|
| 답이 있는 질문 | 34 | 1 | 0 |
| 답이 없는 질문 | - | 0 | 5 |

## 유형별

| 유형 | 문항 | 정답률 | retrieval_hit |
|---|---|---|---|
| fact | 20 | 1.0 | 1.0 |
| reasoning | 9 | 1.0 | 1.0 |
| summary | 6 | 0.833 | 1.0 |
| unanswerable | 5 | 1.0 | None |

## 틀리거나 채점하지 못한 문항

- **q25** (summary, answered) 산업기능요원 편입이 취소되는 사유를 모두 알려주세요.
  - 검색: 병역법 제41조(전문연구요원과 산업기능요원의 편입취소 및 의무부과), 병역법 제41조(전문연구요원과 산업기능요원의 편입취소 및 의무부과), 병역법 시행령 제92조(전문연구요원 등의 편입취소자 처리)
  - 답변: 산업기능요원 편입은 다음 사유 중 하나에 해당하면 취소됩니다. [1]
1. 거짓 진술·자료 제출 등 부정한 방법으로 법 제38조의2를 위반하여 편입하거나 전직한 경우. [1]
2. 금품 수수 등 부정한 방법으로 편입하거나 전직한 경우(첫 번째 사유에 해당하는 경우는 제외). [1]
3. 의무복무기간을 35세까지 마칠 수 없는 경우. [1]
4. 법 제40조
