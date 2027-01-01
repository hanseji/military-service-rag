"""답변은 만들지 않고 검색만 평가한다. 문항 100개에 200원쯤 들고, 대부분 순위를 다시 매기는 비용이다.

사용법: python -m eval.retrieval                            설정 고르기 (dev)
        python -m eval.retrieval --data eval/check.jsonl   고른 설정 확인

- hit: 정답 조문이 하나라도 top-k에 든 비율. dev와 check의 정답 조문은 하나만 찾아도 답할 수 있다.
- 최저 점수: 질문마다 가장 비슷한 청크의 점수를 구했을 때 그중 최솟값.
  MIN_SCORE를 dev의 이 값보다 조금 낮게 잡으면 답할 수 있는 질문을 거절하지 않는다.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from app import config
from app.jsonl import read_jsonl
from app.rag import RAG
from eval import metrics
from eval.runs import DEV

# 한 번에 한 가지만 바꿔 비교한다
SETUPS = {
    "fixed-dense": {"strategy": "fixed", "search_mode": "dense", "query_rewrite": False, "rerank_candidates": 0},
    "article-dense": {"strategy": "article", "search_mode": "dense", "query_rewrite": False, "rerank_candidates": 0},
    "article-hybrid": {"strategy": "article", "search_mode": "hybrid", "query_rewrite": False, "rerank_candidates": 0},
    "article-dense-rewrite": {"strategy": "article", "search_mode": "dense", "query_rewrite": True, "rerank_candidates": 0},
    "article-hybrid-rewrite": {"strategy": "article", "search_mode": "hybrid", "query_rewrite": True, "rerank_candidates": 0},
    "article-hybrid-rewrite-rerank": {"strategy": "article", "search_mode": "hybrid", "query_rewrite": True, "rerank_candidates": 20},
}


def evaluate(rag: RAG, items: list[dict], top_k: int) -> dict:
    with ThreadPoolExecutor(8) as pool:
        results = [result for _, result, _ in pool.map(lambda item: rag.retrieve(item["question"], top_k), items)]
    found = [metrics.retrieval(item, [hit["article_ids"] for hit in result["retrieved"]])
             for item, result in zip(items, results, strict=True)]
    return {"hit": mean(f["hit"] for f in found), "mrr": mean(f["reciprocal_rank"] for f in found),
            "lowest_score": min(result["best_score"] for result in results)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DEV)
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--setups", nargs="+", default=list(SETUPS), choices=list(SETUPS))
    args = parser.parse_args()
    items = [item for item in read_jsonl(args.data) if item["answerable"]]

    print(f"{args.data.name} {len(items)}개\n")
    print(f"| 설정 | hit@{args.top_k} | MRR | 최저 점수 |\n|---|---|---|---|")
    for name in args.setups:
        result = evaluate(RAG(**SETUPS[name], min_score=0.0), items, args.top_k)
        print(f"| {name} | {result['hit']:.3f} | {result['mrr']:.3f} | {result['lowest_score']:.3f} |")


if __name__ == "__main__":
    main()
