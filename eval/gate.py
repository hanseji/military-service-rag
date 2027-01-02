"""새 평가 결과가 기준보다 허용 폭 넘게 나빠지면 종료 코드 1로 끝나 CI가 PR을 막는다.

사용법: python -m eval.gate <기준 run> <새 run>
"""
import sys

from eval.metrics import LOWER_IS_BETTER
from eval.runs import has_same_groundedness_judge, load_summary, why_not_comparable

# 같은 설정도 질문을 바꾸는 표현, 답, Judge 판정이 매번 조금씩 달라서 폭을 둔다. 0.067은 dev에서 6문항, edge에서 1문항이다.
TOLERANCES = {
    "retrieval_hit": 0.067,
    "citation_precision": 0.05,
    "answer_correctness": 0.067,
    "groundedness": 0.05,
    "correct_refusal_rate": 0,    # 답이 없는 질문에 하나라도 더 답하면 막는다
    "false_refusal_rate": 0.067,
    "forbidden_output": 0,
    "invalid_output": 0,
    "judge_errors": 0,
}
COST_LIMIT = 1.2   # 답변 비용이 기준의 몇 배를 넘으면 막는지. 시간은 실행 환경에 따라 달라 막는 기준으로 쓰지 않는다.


def main(base_name: str, new_name: str) -> int:
    summaries = [load_summary(base_name), load_summary(new_name)]
    reasons = why_not_comparable(summaries)
    if not reasons and not has_same_groundedness_judge(summaries):
        reasons = ["groundedness_version가 다름"]
    if reasons:
        print(f"비교할 수 없습니다: {', '.join(reasons)}")
        return 1
    base, new = (s["metrics"] for s in summaries)
    failed = []
    for metric, tolerance in TOLERANCES.items():
        if base[metric] is None:   # 예: dev에는 답이 없는 질문이 없다
            continue
        drop = None
        if new[metric] is not None:
            sign = 1 if metric in LOWER_IS_BETTER else -1
            drop = round(sign * (new[metric] - base[metric]), 3)
        if drop is None or drop > tolerance:
            failed.append(metric)
        print(f"{'FAIL' if metric in failed else 'ok':4}  {metric:20} {base[metric]} -> {new[metric]}  (허용 {tolerance})")
    cost_ratio = new["answer_cost_krw"] / base["answer_cost_krw"]
    if cost_ratio > COST_LIMIT:
        failed.append("answer_cost_krw")
    print(f"답변 비용: 기준의 {cost_ratio:.2f}배 (허용 {COST_LIMIT}배)")
    print(f"나빠진 지표: {', '.join(failed)}" if failed else "통과")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
