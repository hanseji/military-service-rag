"""문항 파일 하나를 채점하고 리포트를 만든다.

사용법: python -m eval.run --name luna                            설정 고르기 (dev)
        python -m eval.run --name edge --data eval/edge.jsonl      까다로운 입력 확인
        python -m eval.run --name final --data eval/gold.jsonl     최종 점수. 설정을 모두 정한 뒤에만

결과: eval/runs/<name>/의 results.jsonl(문항별), summary.json(지표와 실행 조건), report.md
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import openai

from app import config
from app.chunking import STRATEGIES, label, load_articles
from app.jsonl import read_jsonl, write_jsonl
from app.rag import RAG
from eval import judge, metrics
from eval.runs import DEV, RUNS


def sha256(path: Path) -> str:
    """줄바꿈을 통일하고 계산한다. 그대로 두면 Windows와 Linux에서 값이 달라진다."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16]


def judge_answer(item: dict, result: dict, articles: dict, repeats: int) -> dict:
    """정답 여부는 repeats번 채점한 다수결로 정한다."""
    reference = "\n\n".join(f"[{label(articles[i])}]\n" + "\n".join(articles[i]["paragraphs"])
                            for i in item["gold_articles"])
    votes = [judge.correctness(item["question"], result["answer"], item["must_include"], reference)
             for _ in range(repeats)]
    grounded = judge.groundedness(result["answer"], result["citations"])
    scores = {"correct": None, "judge_votes": votes, "judge_errors": [*votes, grounded].count(None)}
    if passes := [vote["pass"] for vote in votes if vote]:
        scores["correct"] = float(sum(passes) > len(passes) / 2)
        if len(passes) > 1:
            scores["judge_agreement"] = float(len(set(passes)) == 1)
    if grounded:
        scores |= {"groundedness": grounded["score"], "unsupported_claims": grounded["unsupported"]}
    return scores


def evaluate_item(rag: RAG, item: dict, top_k: int, repeats: int, articles: dict) -> dict:
    result = rag.answer(item["question"], top_k=top_k)
    row = {
        **{k: item[k] for k in ("id", "type", "answerable", "question", "must_include")},
        **{k: result[k] for k in ("status", "answer", "reason")},
        "retrieved": [r["label"] for r in result["retrieved"]],
        "cited": [c["label"] for c in result["citations"]],
        "forbidden": [s for s in item.get("must_not_include", []) if s in result["answer"]],
        **result["usage"],
    }
    answered = result["status"] == "answered"
    if item["answerable"]:
        row |= metrics.retrieval(item, [r["article_ids"] for r in result["retrieved"]])
        row["citation_precision"] = metrics.citation_precision(item, result["citations"])
        row |= judge_answer(item, result, articles, repeats) if answered else {"correct": 0.0}
    else:
        row["correct"] = float(not answered)
    if row["forbidden"]:
        row["correct"] = 0.0
    return row


def try_evaluate(rag: RAG, item: dict, *args) -> dict:
    """한 문항에서 API 오류가 나도 이미 돈을 낸 나머지 결과를 잃지 않게 기록하고 계속한다."""
    try:
        return evaluate_item(rag, item, *args)
    except openai.APIError as error:
        return {"id": item["id"], "type": item["type"], "question": item["question"], "error": repr(error)}


def report(summary: dict, rows: list[dict]) -> str:
    info, scores = summary["run"], summary["metrics"]
    outcomes = scores["outcomes"]
    lines = [
        f"# {info['name']}", "",
        f"- 실행: {info['timestamp']}",
        f"- 설정: `{json.dumps(info['config'], ensure_ascii=False)}`",
        f"- Judge: {info['judge_model']} ({info['judge_version']}), {info['judge_repeats']}회 채점",
        f"- 문항: {info['data_file']} {scores['n']}개 채점", "",
        "| 지표 | 값 | 설명 |", "|---|---|---|",
        *(f"| {name} | {scores[name]} | {doc} |" for name, doc in metrics.METRIC_DOC.items()), "",
        "## 답변과 거절", "",
        "| | 맞게 답함 | 틀리게 답함 | 거절 |", "|---|---|---|---|",
        f"| 답이 있는 질문 | {outcomes['answered_correct']} | {outcomes['answered_wrong']} | {outcomes['false_refusal']} |",
        f"| 답이 없는 질문 | - | {outcomes['hallucinated']} | {outcomes['correct_refusal']} |", "",
        "## 유형별", "",
        "| 유형 | 문항 | 정답률 | retrieval_hit |", "|---|---|---|---|",
        *(f"| {name} | {t['n']} | {t['correct']} | {t['retrieval_hit']} |" for name, t in scores["by_type"].items()), "",
        "## 틀리거나 채점하지 못한 문항", "",
    ]
    for row in rows:
        if "error" in row:
            lines.append(f"- **{row['id']}** API 오류: {row['error']}")
        elif not row["correct"]:
            lines += [f"- **{row['id']}** ({row['type']}, {row['status']}) {row['question']}",
                      f"  - 검색: {', '.join(row['retrieved'][:3])}",
                      f"  - 답변: {row['answer'][:200]}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", type=Path, default=DEV)
    parser.add_argument("--strategy", default=config.CHUNK_STRATEGY, choices=list(STRATEGIES))
    parser.add_argument("--search", default="dense", choices=["dense", "hybrid"])
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--min-score", type=float, default=config.MIN_SCORE)
    parser.add_argument("--judge-repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="앞에서 n개만")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    folder = RUNS / args.name
    if folder.exists():   # 돈을 들인 결과와, 그 결과를 보고 한 사람 채점을 지킨다
        parser.error(f"{folder} 가 이미 있습니다. 다른 이름을 쓰세요.")

    items = read_jsonl(args.data)[:args.limit]
    articles = {a["id"]: a for a in load_articles()}
    rag = RAG(args.strategy, args.search, args.min_score)
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda item: try_evaluate(rag, item, args.top_k, args.judge_repeats, articles), items))

    summary = {
        "run": {
            "name": args.name, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": rag.describe(args.top_k),
            "served_models": sorted({r["model"] for r in rows if r.get("model")}),   # API가 실제로 답한 모델
            "judge_model": config.JUDGE_MODEL, "judge_version": judge.JUDGE_VERSION,
            "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT, "judge_repeats": args.judge_repeats,
            "data_file": args.data.name, "data_sha256": sha256(args.data), "corpus_sha256": sha256(config.ARTICLES),
        },
        "metrics": metrics.summarize(rows),
    }
    write_jsonl(folder / "results.jsonl", rows)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    text = report(summary, rows)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
