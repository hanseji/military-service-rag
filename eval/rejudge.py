"""저장된 답을 다시 채점한다. 답을 새로 만들지 않아 비용이 적게 들고, 답이 달라져 점수가 바뀌는 일도 없다.

사용법: python -m eval.rejudge <run> ... [--keep-groundedness]

문항의 정답이나 Judge 프롬프트를 고친 뒤에 쓴다. 바뀐 것만 다시 채점한다.
- 정답(must_include, gold_articles)을 고친 문항: 검색 지표와 정답 여부
- 버전을 올린 프롬프트: 그 프롬프트로 채점하는 모든 답. 근거 채점은 비용이 커서 --keep-groundedness로 뺄 수 있다.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from app import config
from app.chunking import build_chunks, load_articles
from app.jsonl import read_jsonl
from eval import judge, metrics
from eval.run import judge_correctness, judge_groundedness, save_results, sha256
from eval.runs import EVAL_DIR, RUNS, load_summary

WORKERS = 8


def update_answer_key(row: dict, item: dict, article_ids: dict[str, list[str]]) -> tuple[dict, bool]:
    """정답을 문항 파일의 것으로 바꾸고 검색 지표를 다시 계산한다. (새 결과, 정답이 바뀌었는지)를 돌려준다."""
    if row["question"] != item["question"]:
        raise ValueError(f"{row['id']}: 질문이 바뀌어 답부터 새로 만들어야 합니다.")
    answer_key = {k: item[k] for k in ("must_include", "gold_articles")}
    is_changed = any(row[k] != value for k, value in answer_key.items())
    cited = [{"article_ids": article_ids[label]} for label in row["cited"]]
    return {**row, **answer_key,
            **metrics.retrieval(item, [article_ids[label] for label in row["retrieved"]]),
            "citation_precision": metrics.citation_precision(item, cited)}, is_changed


def rejudge(name: str, keep_groundedness: bool = False) -> dict:
    info, conditions = load_summary(name)["run"], judge.describe()
    if keep_groundedness:
        conditions["groundedness_version"] = info["groundedness_version"]
    data = EVAL_DIR / info["data_file"]
    if info["corpus_sha256"] != sha256(config.ARTICLES):
        sys.exit(f"{name}: 법령이 바뀌어 답부터 새로 만들어야 합니다.")
    items = {item["id"]: item for item in read_jsonl(data)}
    articles = {a["id"]: a for a in load_articles()}
    strategy = info["config"]["strategy"]
    chunks = build_chunks(strategy) if strategy else []   # RAG 없이 답한 run에는 근거가 없다
    article_ids = {c.label: c.article_ids for c in chunks}

    def is_outdated(version: str) -> bool:
        return any(info[k] != conditions[k] for k in ("judge_model", "judge_reasoning_effort", version))

    def update(row: dict) -> dict:
        item = items[row["id"]]
        if not item["answerable"]:
            return row
        row, is_key_changed = update_answer_key(row, item, article_ids)
        if row["status"] != "answered":
            return row
        if is_key_changed or is_outdated("correctness_version"):
            row |= judge_correctness(item, row["answer"], articles)
            if row["forbidden"]:
                row["correct"] = 0.0
        if is_outdated("groundedness_version"):
            # 결과에는 조문 이름만 있어서, 나뉜 조문은 어느 쪽을 인용했는지 몰라 양쪽을 모두 준다
            evidence = [c.text for c in chunks if c.label in row["cited"]]
            row |= judge_groundedness(item["question"], row["answer"], evidence)
        return row

    with ThreadPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(update, read_jsonl(RUNS / name / "results.jsonl")))
    rejudged_at = datetime.now(UTC).isoformat(timespec="seconds")
    return save_results(name, info | conditions | {"data_sha256": sha256(data), "rejudged_at": rejudged_at}, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--keep-groundedness", action="store_true", help="groundedness는 예전 채점을 그대로 둔다")
    args = parser.parse_args()
    for run_name in args.runs:
        before, after = load_summary(run_name)["metrics"], rejudge(run_name, args.keep_groundedness)
        changed = [f"{k} {before[k]} -> {after[k]}" for k in metrics.METRIC_DOC if before[k] != after[k]]
        print(f"{run_name}: {', '.join(changed) or '점수가 같음'}")
