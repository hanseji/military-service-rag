"""저장된 평가 결과를 한 표로 비교한다.

사용법: python -m eval.compare <run1> <run2> ...
"""
import sys
from math import comb

from app.jsonl import read_jsonl
from eval.metrics import LOWER_IS_BETTER, METRIC_DOC
from eval.runs import (
    RUNS,
    has_same_groundedness_judge,
    load_summary,
    why_not_comparable,
)


def change(metric: str, first: float | None, last: float | None) -> str:
    if first is None or last is None:
        return ""
    diff = round(last - first, 3)
    if diff == 0:
        return "같음"
    improved = (diff < 0) == (metric in LOWER_IS_BETTER)
    return f"{diff:+} ({'개선' if improved else '악화'})"


def p_value(gained: int, lost: int) -> float:
    """부호 검정. 두 설정의 실력이 같다고 할 때 이만큼 또는 더 한쪽으로 쏠릴 확률이다."""
    n = gained + lost
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)


def changed_questions(first: str, last: str, field: str) -> str:
    before, after = ({row["id"]: row.get(field) for row in read_jsonl(RUNS / name / "results.jsonl")}
                     for name in (first, last))
    pairs = [(before[i], after[i]) for i in before if before[i] is not None and after[i] is not None]
    gained = sum(a > b for b, a in pairs)
    lost = sum(a < b for b, a in pairs)
    return f"새로 맞힌 문항 {gained}, 새로 틀린 문항 {lost}, p값 {p_value(gained, lost):.3f}"


def main(names: list[str]):
    summaries = [load_summary(name) for name in names]
    if reasons := why_not_comparable(summaries):
        sys.exit(f"비교할 수 없습니다: {', '.join(reasons)}")
    print("| 지표 | " + " | ".join(names) + " | 처음과 마지막 비교 |")
    print("|---" * (len(names) + 2) + "|")
    for metric in METRIC_DOC:
        if metric == "groundedness" and not has_same_groundedness_judge(summaries):
            print("| groundedness |" + " - |" * len(names) + " 채점 기준이 달라 비교하지 않음 |")
            continue
        values = [s["metrics"][metric] for s in summaries]
        print(f"| {metric} | " + " | ".join(map(str, values)) + f" | {change(metric, values[0], values[-1])} |")
    print(f"\n검색: {changed_questions(names[0], names[-1], 'hit')}")
    print(f"답변: {changed_questions(names[0], names[-1], 'correct')}")


if __name__ == "__main__":
    main(sys.argv[1:])
