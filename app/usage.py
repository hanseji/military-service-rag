"""API 토큰 사용량 기록과 비용 계산.

토큰 수만 저장하고 비용은 볼 때마다 단가표로 계산한다. 단가를 고치면 지난 기록도 다시 계산된다.

사용법: python -m app.usage   (지금까지 쓴 토큰과 비용)
"""
from collections import defaultdict
from datetime import datetime

from app import config
from app.jsonl import append_jsonl, read_jsonl

# 원 / 100만 토큰 (입력, 캐시에서 읽은 입력, 출력), 부가세 별도. 엘리스 모델 라이브러리, 2026년 12월.
# 캐시 단가는 원화로 나와 있지 않아 입력 단가의 비율로 계산했다. Terra 5%는 엘리스 모델 설명, Luna 10%는 OpenAI 가격표.
PRICES = {
    "gpt-6-luna": (141, 14, 708),
    "gpt-6.1-terra": (1417, 71, 7087),
    "text-embedding-3-large": (184, 184, 0),
}
VAT = 1.1   # 크레딧에서 실제로 빠진 금액과 비교해 확인했다


def cost(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float | None:
    """부가세를 더한 비용(원). 단가표에 없는 모델은 None. 0원으로 적으면 공짜로 오해한다."""
    for name, (input_price, cached_price, output_price) in PRICES.items():
        if name in model:   # API가 모델 이름 뒤에 날짜를 붙이기도 한다
            return ((input_tokens - cached_tokens) * input_price + cached_tokens * cached_price
                    + output_tokens * output_price) / 1e6 * VAT
    return None


def total_cost(rows: list[dict]) -> float | None:
    """LLM을 부른 행의 비용 합계. 단가를 모르는 모델이 섞이면 None.

    평가 결과에는 cached_tokens를 남기지 않아 캐시 할인 없이 계산된다. 다시 돌린 run이 더 싸 보이지 않게 하기 위해서다.
    그래도 API가 입력 토큰 수를 줄여서 알려 줄 때가 있어, 곧바로 다시 돌리면 최대 20% 낮게 나온다.
    """
    costs = [cost(r["model"], r["input_tokens"], r["output_tokens"], r.get("cached_tokens", 0))
             for r in rows if r.get("model")]
    return None if None in costs else round(sum(costs), 2)


def record_usage(purpose: str, model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0):
    append_jsonl(config.USAGE_FILE, [{
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"), "purpose": purpose,
        "model": model, "input_tokens": input_tokens, "cached_tokens": cached_tokens,
        "output_tokens": output_tokens}])


def main():
    if not config.USAGE_FILE.exists():
        print("기록이 없습니다.")
        return
    groups = defaultdict(list)
    for row in read_jsonl(config.USAGE_FILE):
        groups[row["purpose"], row["model"]].append(row)
    print("| 용도 | 모델 | 호출 | 입력 토큰 | 그중 캐시 | 출력 토큰 | 비용(원) |\n|---|---|---|---|---|---|---|")
    for (purpose, model), rows in sorted(groups.items()):
        input_tokens, cached_tokens, output_tokens = (
            sum(r.get(k, 0) for r in rows) for k in ("input_tokens", "cached_tokens", "output_tokens"))
        print(f"| {purpose} | {model} | {len(rows)} | {input_tokens:,} | {cached_tokens:,} | {output_tokens:,} "
              f"| {total_cost(rows)} |")


if __name__ == "__main__":
    main()
