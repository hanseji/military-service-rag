"""Judge가 맞는 답과 틀린 답을 구별하는지 시험한다.

사용법: python -m eval.judge_test --name judge-v2

judge_cases.jsonl은 맞는 답 20개와, 그 답을 한 군데만 틀리게 바꾼 답 20개다. 맞는지 미리 알고 있어서
평가 결과에 오답이 적어도 Judge가 오답을 놓치는지 알 수 있다. 앞 20개는 질문이 모두 달라 사람 채점에도 쓴다.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

from app import config
from app.chunking import label, load_articles
from app.jsonl import read_jsonl, write_jsonl
from eval import judge
from eval.run import judge_answer
from eval.runs import EVAL_DIR, RUNS, save_summary

CASES = EVAL_DIR / "judge_cases.jsonl"
QUESTIONS = EVAL_DIR / "check.jsonl"


def rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarize(rows: list[dict]) -> dict:
    right = [r for r in rows if r["is_correct"]]
    wrong = [r for r in rows if not r["is_correct"]]
    # 사실을 빠뜨리기만 한 답은 적힌 내용이 모두 근거에 있으므로 groundedness로는 잡을 수 없다
    ungrounded = [r for r in wrong if r["changed"] != "누락"]
    return {
        "right_answers_passed": rate([r["correct"] == 1 for r in right]),
        "wrong_answers_caught": rate([r["correct"] == 0 for r in wrong]),
        "agreement": rate([r["judge_agreement"] == 1 for r in rows if "judge_agreement" in r]),
        "right_answers_grounded": rate([r["groundedness"] == 1 for r in right]),
        "wrong_answers_ungrounded": rate([r["groundedness"] < 1 for r in ungrounded]),
        "misjudged": [r["id"] for r in rows if r["correct"] != r["is_correct"]],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    folder = RUNS / args.name
    if folder.exists():
        sys.exit(f"{folder} 가 이미 있습니다. 다른 이름을 쓰세요.")
    questions = {item["id"]: item for item in read_jsonl(QUESTIONS)}
    articles = {a["id"]: a for a in load_articles()}

    def evaluate(case: dict) -> dict:
        item = questions[case["question_id"]]
        evidence = [articles[i] for i in item["gold_articles"]]
        citations = [{"n": n, "text": "\n".join(a["paragraphs"])} for n, a in enumerate(evidence, 1)]
        return {**case, "question": item["question"], "must_include": item["must_include"],
                "cited": [label(a) for a in evidence],
                **judge_answer(item, {"answer": case["answer"], "citations": citations}, articles, args.repeats)}

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(evaluate, read_jsonl(CASES)))
    write_jsonl(folder / "results.jsonl", rows)
    scores = summarize(rows)
    save_summary(args.name, {"judge_model": config.JUDGE_MODEL, "judge_version": judge.JUDGE_VERSION,
                             "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT, "repeats": args.repeats, **scores})
    for name, value in scores.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
