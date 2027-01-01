"""API 토큰 사용량 기록과 비용 계산.

토큰 수만 저장하고 비용은 볼 때마다 단가표로 계산한다. 단가를 고치면 지난 기록도 다시 계산된다.

사용법: python -m app.usage   (지금까지 쓴 토큰과 비용)
"""
from collections import defaultdict
from datetime import datetime

from app import config
from app.jsonl import append_jsonl, read_jsonl

# 원 / 100만 토큰 (입력, 출력), 부가세 별도. 엘리스 모델 라이브러리, 2026년 12월.
PRICES = {
    "gpt-6-luna": (141, 708),
    "gpt-6.1-terra": (1417, 7087),
    "text-embedding-3-large": (184, 0),
}
VAT = 1.1   # 크레딧에서 실제로 빠진 금액과 비교해 확인했다


def cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """부가세를 더한 비용(원). 단가표에 없는 모델은 None. 0원으로 적으면 공짜로 오해한다."""
    for name, (input_price, output_price) in PRICES.items():
        if name in model:   # API가 모델 이름 뒤에 날짜를 붙이기도 한다
            return (input_tokens * input_price + output_tokens * output_price) / 1e6 * VAT
    return None


def total_cost(rows: list[dict]) -> float | None:
    """LLM을 부른 행의 비용 합계. 단가를 모르는 모델이 섞이면 None."""
    costs = [cost(r["model"], r["input_tokens"], r["output_tokens"]) for r in rows if r.get("model")]
    return None if None in costs else round(sum(costs), 2)


def record_usage(purpose: str, model: str, input_tokens: int, output_tokens: int):
    append_jsonl(config.USAGE_FILE, [{
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"), "purpose": purpose,
        "model": model, "input_tokens": input_tokens, "output_tokens": output_tokens}])


def main():
    if not config.USAGE_FILE.exists():
        print("기록이 없습니다.")
        return
    groups = defaultdict(list)
    for row in read_jsonl(config.USAGE_FILE):
        groups[row["purpose"], row["model"]].append(row)
    print("| 용도 | 모델 | 호출 | 입력 토큰 | 출력 토큰 | 비용(원) |\n|---|---|---|---|---|---|")
    for (purpose, model), rows in sorted(groups.items()):
        input_tokens, output_tokens = (sum(r[k] for r in rows) for k in ("input_tokens", "output_tokens"))
        print(f"| {purpose} | {model} | {len(rows)} | {input_tokens:,} | {output_tokens:,} | {total_cost(rows)} |")


if __name__ == "__main__":
    main()
