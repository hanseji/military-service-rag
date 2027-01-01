"""문항 파일 하나를 채점하고 리포트를 만든다.

사용법: python -m eval.run --name luna                            설정 고르기 (dev)
        python -m eval.run --name edge --data eval/edge.jsonl      까다로운 입력 확인
        python -m eval.run --name final --data eval/gold.jsonl     최종 점수. 설정을 모두 정한 뒤에만

결과: eval/runs/<name>/의 results.jsonl(문항별), summary.json(실행 조건과 지표), report.md
도중에 멈추거나 오류가 난 문항이 있으면 같은 명령을 다시 실행한다. 남은 문항만 채점한다.
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from app import config
from app.chunking import STRATEGIES, label, load_articles
from app.jsonl import append_jsonl, read_jsonl, write_jsonl
from app.rag import RAG
from eval import judge, metrics
from eval.runs import DEV, RUNS, load_summary, save_summary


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
        "rejected_answer": result.get("rejected_answer"),   # 인용이 없어 내보내지 않은 답
        "search_text": result["search_text"],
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
    """한 문항에서 오류가 나도 기록하고 나머지를 계속 채점한다."""
    try:
        return evaluate_item(rag, item, *args)
    except Exception as error:   # API 오류뿐 아니라 깨진 응답도 온다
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
            lines.append(f"- **{row['id']}** 오류: {row['error']}")
        elif not row["correct"]:
            lines += [f"- **{row['id']}** ({row['type']}, {row['status']}) {row['question']}",
                      f"  - 검색: {', '.join(row['retrieved'][:3])}",
                      f"  - 답변: {row['answer'][:200]}"]
    return "\n".join(lines) + "\n"


def start_or_resume(folder: Path, info: dict) -> list[dict]:
    """새 run이면 실행 조건을 저장한다. 멈췄거나 오류가 난 run이면 이미 채점한 문항을 돌려준다."""
    if not folder.exists():
        write_jsonl(folder / "results.jsonl", [])
        save_summary(folder.name, {"run": info})
        return []
    previous = load_summary(folder.name)
    if any(previous["run"].get(k) != v for k, v in info.items()):
        sys.exit(f"{folder} 는 조건이 다른 run입니다. 다른 이름을 쓰세요.")
    if "metrics" in previous and not previous["metrics"]["errors"]:
        sys.exit(f"{folder} 는 이미 끝난 run입니다. 다른 이름을 쓰세요.")
    return [row for row in read_jsonl(folder / "results.jsonl") if "error" not in row]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--data", type=Path, default=DEV)
    parser.add_argument("--strategy", default=config.CHUNK_STRATEGY, choices=list(STRATEGIES))
    parser.add_argument("--search", default=config.SEARCH_MODE, choices=["dense", "hybrid"])
    parser.add_argument("--rewrite", default=config.QUERY_REWRITE, action=argparse.BooleanOptionalAction,
                        help="질문을 법령 용어로 바꿔 함께 검색")
    parser.add_argument("--rerank", type=int, default=config.RERANK_CANDIDATES, help="순위를 다시 매길 후보 수")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--min-score", type=float, default=config.MIN_SCORE)
    parser.add_argument("--judge-repeats", type=int, default=1)
    parser.add_argument("--limit", type=int, help="앞에서 n개만")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    items = read_jsonl(args.data)[:args.limit]
    articles = {a["id"]: a for a in load_articles()}
    rag = RAG(args.strategy, args.search, args.min_score, args.rewrite, args.rerank)
    info = {
        "name": args.name, "config": rag.describe(args.top_k),
        "judge_model": config.JUDGE_MODEL, "judge_version": judge.JUDGE_VERSION,
        "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT, "judge_repeats": args.judge_repeats,
        "data_file": args.data.name, "data_sha256": sha256(args.data), "corpus_sha256": sha256(config.ARTICLES),
    }
    folder = RUNS / args.name
    done = start_or_resume(folder, info)

    def evaluate_and_save(item: dict) -> dict:
        row = try_evaluate(rag, item, args.top_k, args.judge_repeats, articles)
        append_jsonl(folder / "results.jsonl", [row])   # 도중에 멈춰도 채점한 문항은 남는다
        return row

    done_ids = {row["id"] for row in done}
    with ThreadPoolExecutor(args.workers) as pool:
        done += pool.map(evaluate_and_save, [item for item in items if item["id"] not in done_ids])
    by_id = {row["id"]: row for row in done}
    rows = [by_id[item["id"]] for item in items]

    info["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    info["served_models"] = sorted({r["model"] for r in rows if r.get("model")})   # API가 실제로 답한 모델
    summary = {"run": info, "metrics": metrics.summarize(rows)}
    write_jsonl(folder / "results.jsonl", rows)
    save_summary(args.name, summary)
    text = report(summary, rows)
    (folder / "report.md").write_text(text, encoding="utf-8")
    print(text)
    if errors := summary["metrics"]["errors"]:
        print(f"{errors}개 문항에서 오류가 났습니다. 같은 명령을 다시 실행하면 그 문항만 채점합니다.")


if __name__ == "__main__":
    main()
