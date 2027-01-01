"""저장된 평가 결과를 한 표로 비교한다.

사용법: python -m eval.compare <run1> <run2> ...
"""
import sys

from eval.metrics import LOWER_IS_BETTER, METRIC_DOC
from eval.runs import differing_conditions, load_summary


def change(metric: str, first: float | None, last: float | None) -> str:
    if first is None or last is None:
        return ""
    diff = round(last - first, 3)
    if diff == 0:
        return "같음"
    improved = (diff < 0) == (metric in LOWER_IS_BETTER)
    return f"{diff:+} ({'개선' if improved else '악화'})"


def main(names: list[str]):
    summaries = [load_summary(name) for name in names]
    if different := differing_conditions(summaries):
        print(f"주의: 채점 조건이 달라 직접 비교할 수 없습니다 ({', '.join(different)})\n")
    print("| 지표 | " + " | ".join(names) + " | 처음과 마지막 비교 |")
    print("|---" * (len(names) + 2) + "|")
    for metric in METRIC_DOC:
        values = [s["metrics"][metric] for s in summaries]
        print(f"| {metric} | " + " | ".join(map(str, values)) + f" | {change(metric, values[0], values[-1])} |")


if __name__ == "__main__":
    main(sys.argv[1:])
