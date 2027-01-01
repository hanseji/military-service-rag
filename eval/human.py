"""Judge가 사람과 같은 판정을 하는지 확인한다.

사용법: python -m eval.human export <run>   답 20개를 골라 채점표 eval/human/<run>.csv를 만든다. Judge 판정은 넣지 않는다.
        (human_pass 칸에 맞으면 1, 틀리면 0을 직접 적는다)
        python -m eval.human align <run>    일치율과 Cohen's kappa를 계산한다.
"""
import csv
import json
import random
import sys

from app.jsonl import read_jsonl
from eval.runs import EVAL_DIR, RUNS

HUMAN = EVAL_DIR / "human"
SAMPLE_SIZE = 20


def judged_rows(name: str) -> list[dict]:
    """Judge가 채점한 문항. 거절한 답은 코드가 판정하므로 뺀다."""
    return [row for row in read_jsonl(RUNS / name / "results.jsonl")
            if "judge_votes" in row and row["correct"] is not None]


def sample(rows: list[dict]) -> list[dict]:
    """Judge가 틀렸다고 한 답은 적어서 전부 넣고, 나머지는 맞다고 한 답에서 무작위로 채운다."""
    failed = [row for row in rows if not row["correct"]][:SAMPLE_SIZE]
    passed = [row for row in rows if row["correct"]]
    picker = random.Random(0)   # 다시 만들어도 같은 문항이 나오게 한다
    chosen = failed + picker.sample(passed, min(len(passed), SAMPLE_SIZE - len(failed)))
    picker.shuffle(chosen)      # 순서를 보고 판정을 짐작하지 못하게 한다
    return chosen


def as_text(value: str) -> str:
    """엑셀은 =, +, -, @로 시작하는 칸을 수식으로 읽는다. 목록으로 쓴 답이 깨지지 않게 작은따옴표를 붙인다."""
    return "'" + value if value.startswith(("=", "+", "-", "@")) else value


def export(name: str):
    path = HUMAN / f"{name}.csv"
    if path.exists():
        sys.exit(f"{path} 가 이미 있습니다. 채점한 내용을 지키려고 멈춥니다.")
    HUMAN.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:   # BOM이 없으면 엑셀에서 한글이 깨진다
        writer = csv.writer(f)
        writer.writerow(["id", "question", "must_include", "answer", "cited", "human_pass", "memo"])
        for row in sample(judged_rows(name)):
            texts = (row["question"], " / ".join(row["must_include"]), row["answer"], " / ".join(row["cited"]))
            writer.writerow([row["id"], *map(as_text, texts), "", ""])
    print(f"-> {path}")


def kappa(pairs: list[tuple[int, int]]) -> float | None:
    """우연히 일치할 확률을 뺀 일치도. 양쪽이 모든 문항에 같은 판정만 했으면 계산할 수 없어 None."""
    n = len(pairs)
    observed = sum(human == judge for human, judge in pairs) / n
    human_yes = sum(human for human, _ in pairs) / n
    judge_yes = sum(judge for _, judge in pairs) / n
    by_chance = human_yes * judge_yes + (1 - human_yes) * (1 - judge_yes)
    return round((observed - by_chance) / (1 - by_chance), 3) if by_chance < 1 else None


def align(name: str):
    judge = {row["id"]: int(row["correct"]) for row in judged_rows(name)}
    with (HUMAN / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        human = {row["id"]: int(row["human_pass"]) for row in csv.DictReader(f) if row["human_pass"].strip()}
    if not human:
        sys.exit("human_pass 칸이 모두 비어 있습니다.")
    pairs = [(human[i], judge[i]) for i in human]
    disagreements = [i for i in human if human[i] != judge[i]]
    text = json.dumps({
        "n": len(pairs),
        "agreement": round(1 - len(disagreements) / len(pairs), 3),
        "cohen_kappa": kappa(pairs),
        "human_pass_judge_fail": pairs.count((1, 0)),
        "human_fail_judge_pass": pairs.count((0, 1)),
        "disagreements": disagreements,
    }, ensure_ascii=False, indent=2)
    (HUMAN / f"{name}.alignment.json").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    {"export": export, "align": align}[sys.argv[1]](sys.argv[2])
