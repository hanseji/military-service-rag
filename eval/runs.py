"""문항 파일과 저장된 평가 결과의 위치, 결과끼리 비교할 수 있는지 확인하는 함수."""
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEV = EVAL_DIR / "dev.jsonl"
RUNS = EVAL_DIR / "runs"


def load_summary(name: str) -> dict:
    return json.loads((RUNS / name / "summary.json").read_text(encoding="utf-8"))


def differing_conditions(summaries: list[dict]) -> list[str]:
    """서로 다른 채점 조건. 하나라도 있으면 점수를 직접 비교할 수 없다."""
    keys = ("data_sha256", "corpus_sha256", "judge_model", "judge_version", "judge_reasoning_effort")
    different = [k for k in keys if len({s["run"][k] for s in summaries}) > 1]
    if len({s["metrics"]["n"] for s in summaries}) > 1:   # 일부만 돌렸거나 API 오류로 빠진 문항이 있다
        different.append("채점한 문항 수")
    return different
