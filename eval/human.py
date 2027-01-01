"""Judge가 사람과 같은 판정을 하는지 확인한다.

사용법: python -m eval.human export <run> <개수>   채점표 eval/human/<run>.csv에 답을 더한다. Judge 판정은 넣지 않는다.
        (human_pass 칸에 맞으면 1, 틀리면 0을 직접 적는다. 판단하기 어려우면 비워 둔다)
        python -m eval.human align <run> ...        채점표를 합쳐 일치율과 Cohen's kappa를 계산한다.
"""
import csv
import json
import random
import sys
from math import comb

from app.jsonl import read_jsonl
from eval.runs import EVAL_DIR, RUNS

HUMAN = EVAL_DIR / "human"
COLUMNS = ["id", "question", "must_include", "answer", "cited", "human_pass", "memo"]


def judged_rows(name: str) -> list[dict]:
    """Judge가 채점한 문항. 거절한 답은 코드가 판정하므로 뺀다."""
    return [row for row in read_jsonl(RUNS / name / "results.jsonl")
            if "judge_votes" in row and row["correct"] is not None]


def read_sheet(name: str) -> list[dict]:
    path = HUMAN / f"{name}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def sample(rows: list[dict], count: int) -> list[dict]:
    """Judge가 틀렸다고 한 답은 적어서 먼저 넣고, 나머지는 맞다고 한 답에서 무작위로 채운다."""
    failed = [row for row in rows if not row["correct"]][:count]
    passed = [row for row in rows if row["correct"]]
    picker = random.Random(0)   # 다시 만들어도 같은 문항이 나오게 한다
    chosen = failed + picker.sample(passed, min(len(passed), count - len(failed)))
    picker.shuffle(chosen)      # 순서를 보고 판정을 짐작하지 못하게 한다
    return chosen


def as_text(value: str) -> str:
    """엑셀은 =, +, -, @로 시작하는 칸을 수식으로 읽는다. 목록으로 쓴 답이 깨지지 않게 작은따옴표를 붙인다."""
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def export(name: str, count: str):
    sheet = read_sheet(name)   # 이미 채점한 줄은 그대로 둔다
    done = {row["id"] for row in sheet}
    for row in sample([row for row in judged_rows(name) if row["id"] not in done], int(count)):
        sheet.append({"id": row["id"], "question": as_text(row["question"]), "answer": as_text(row["answer"]),
                      "must_include": as_text(" / ".join(row["must_include"])),
                      "cited": as_text(" / ".join(row["cited"]))})
    HUMAN.mkdir(exist_ok=True)
    path = HUMAN / f"{name}.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:   # BOM이 없으면 엑셀에서 한글이 깨진다
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(sheet)
    print(f"-> {path} ({len(sheet)}개)")


def kappa(pairs: list[tuple[int, int]]) -> float | None:
    """우연히 일치할 확률을 뺀 일치도. 양쪽이 모든 문항에 같은 판정만 했으면 계산할 수 없어 None."""
    n = len(pairs)
    observed = sum(human == judge for human, judge in pairs) / n
    human_yes = sum(human for human, _ in pairs) / n
    judge_yes = sum(judge for _, judge in pairs) / n
    by_chance = human_yes * judge_yes + (1 - human_yes) * (1 - judge_yes)
    return round((observed - by_chance) / (1 - by_chance), 3) if by_chance < 1 else None


def confidence_interval(k: int, n: int) -> list[float]:
    """n개 중 k개가 일치했을 때 실제 일치율의 95% 구간. 이항분포로 계산한다 (Clopper-Pearson)."""
    def at_least(k: int, rate: float) -> float:
        return sum(comb(n, i) * rate ** i * (1 - rate) ** (n - i) for i in range(k, n + 1))

    rates = [i / 1000 for i in range(1001)]
    return [next(r for r in rates if at_least(k, r) >= 0.025),
            next(r for r in reversed(rates) if at_least(k + 1, r) <= 0.975)]


def align(*names: str):
    pairs, disagreements = [], []
    for name in names:
        judge = {row["id"]: int(row["correct"]) for row in judged_rows(name)}
        for row in read_sheet(name):
            if row["human_pass"].strip():
                pairs.append((int(row["human_pass"]), judge[row["id"]]))
                if pairs[-1][0] != pairs[-1][1]:
                    disagreements.append(row["id"])
    if not pairs:
        sys.exit("human_pass 칸이 모두 비어 있습니다.")
    agreed = len(pairs) - len(disagreements)
    text = json.dumps({
        "runs": names,
        "n": len(pairs),
        "agreement": round(agreed / len(pairs), 3),
        "agreement_ci95": confidence_interval(agreed, len(pairs)),
        "cohen_kappa": kappa(pairs),
        "human_pass_judge_pass": pairs.count((1, 1)),
        "human_pass_judge_fail": pairs.count((1, 0)),
        "human_fail_judge_pass": pairs.count((0, 1)),
        "human_fail_judge_fail": pairs.count((0, 0)),
        "disagreements": disagreements,
    }, ensure_ascii=False, indent=2)
    (HUMAN / "alignment.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    {"export": export, "align": align}[sys.argv[1]](*sys.argv[2:])
