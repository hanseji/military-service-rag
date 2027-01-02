"""요청 기록을 날짜별로 집계하고, 기준을 넘은 지표를 표시한다.

사용법: python -m app.trace_report [--days 7]
"""
import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta

import numpy as np

from app import config
from app.jsonl import read_jsonl
from app.usage import total_cost

# 이 값을 넘으면 경고한다. 운영 데이터가 없어 임의로 정한 초깃값이다.
ALERTS = {"invalid_output_rate": 0.02, "no_valid_citation_rate": 0.05, "generation_failed_rate": 0.01,
          "fallback_rate": 0.05, "p95_latency_s": 10.0}


def load(days: int) -> list[dict]:
    rows = []
    for i in range(days):
        path = config.TRACE_DIR / f"{date.today() - timedelta(days=i)}.jsonl"
        if path.exists():
            rows += read_jsonl(path)
    return rows


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    reasons = Counter(r["reason"] for r in rows)
    # 키워드 검색으로 대체된 요청의 점수는 코사인이 아니라서 뺀다
    best_scores = [r["best_score"] for r in rows if r["retrieved"] and "keyword_search" not in r["fallbacks"]]
    summary = {
        "requests": n,
        "answered_rate": sum(r["status"] == "answered" for r in rows) / n,
        **{f"{reason}_rate": reasons[reason] / n for reason in
           ("low_retrieval_score", "no_valid_citation", "invalid_output", "generation_failed")},
        "fallback_rate": sum(bool(r["fallbacks"]) for r in rows) / n,
        "p95_latency_s": float(np.percentile([r["latency_s"] for r in rows], 95)),
        "mean_best_score": float(np.mean(best_scores)) if best_scores else None,
        # 요청마다 마지막에 부른 모델의 단가로 어림한다. 정확한 비용은 호출마다 세는 app.usage로 본다.
        "cost_krw": total_cost(rows),
    }
    summary["alerts"] = [name for name, limit in ALERTS.items() if summary[name] > limit]
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    rows = load(parser.parse_args().days)
    if not rows:
        print("기록이 없습니다.")
        return
    by_day = defaultdict(list)
    for row in rows:
        by_day[row["ts"][:10]].append(row)
    table = {day: summarize(by_day[day]) for day in sorted(by_day)} | {"total": summarize(rows)}
    print("| date | " + " | ".join(table["total"]) + " |")
    print("|---" * (len(table["total"]) + 1) + "|")
    for day, summary in table.items():
        cells = [f"{v:.3f}" if isinstance(v, float) else str(v) for v in summary.values()]
        print(f"| {day} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
