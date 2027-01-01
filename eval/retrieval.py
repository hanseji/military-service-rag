"""LLM 없이 검색만 평가한다. 질문 임베딩 비용(1원 안팎)만 든다.

사용법: python -m eval.retrieval                            설정 고르기 (dev)
        python -m eval.retrieval --data eval/check.jsonl   고른 설정 확인

- hit: 정답 조문이 하나라도 top-k에 든 비율. dev와 check의 정답 조문은 하나만 찾아도 답할 수 있다.
- 최저 점수: 질문마다 가장 비슷한 청크의 점수를 구했을 때 그중 최솟값.
  MIN_SCORE를 dev의 이 값보다 조금 낮게 잡으면 답할 수 있는 질문을 거절하지 않는다.
"""
import argparse
from pathlib import Path
from statistics import mean

from app import config
from app.index import Index
from app.jsonl import read_jsonl
from eval import metrics
from eval.runs import DEV

SETUPS = [("fixed", "dense"), ("article", "dense"), ("article", "hybrid")]


def evaluate(index: Index, mode: str, items: list[dict], top_k: int) -> dict:
    found, best_scores = [], []
    for item in items:
        hits = index.search(item["question"], top_k, mode)
        found.append(metrics.retrieval(item, [chunk.article_ids for chunk, _ in hits]))
        best_scores.append(max(score for _, score in hits))
    return {"hit": mean(f["hit"] for f in found), "mrr": mean(f["reciprocal_rank"] for f in found),
            "lowest_score": min(best_scores)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEV)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    args = parser.parse_args()
    items = [item for item in read_jsonl(args.data) if item["answerable"]]

    print(f"{args.data.name} {len(items)}개\n")
    print(f"| 설정 | hit@{args.top_k} | MRR | 최저 점수 |\n|---|---|---|---|")
    for strategy, mode in SETUPS:
        result = evaluate(Index(strategy), mode, items, args.top_k)
        print(f"| {strategy}-{mode} | {result['hit']:.3f} | {result['mrr']:.3f} | {result['lowest_score']:.3f} |")


if __name__ == "__main__":
    main()
