"""문항 파일과 저장된 평가 결과의 위치, 결과끼리 비교할 수 있는지 확인하는 함수."""
import json
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
DEV = EVAL_DIR / "dev.jsonl"
RUNS = EVAL_DIR / "runs"


def load_summary(name: str) -> dict:
    return json.loads((RUNS / name / "summary.json").read_text(encoding="utf-8"))


def save_summary(name: str, summary: dict):
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    (RUNS / name / "summary.json").write_text(text, encoding="utf-8")


def has_same_groundedness_judge(summaries: list[dict]) -> bool:
    """근거 채점 프롬프트가 같은지. 다르면 groundedness만 비교할 수 없고 나머지 점수는 비교해도 된다."""
    return len({s["run"]["groundedness_version"] for s in summaries}) == 1


def why_not_comparable(summaries: list[dict]) -> list[str]:
    """점수를 직접 비교할 수 없는 이유. 비교할 수 있으면 빈 목록."""
    if not all("metrics" in s for s in summaries):
        return ["끝나지 않은 run이 있음"]
    keys = ("data_sha256", "corpus_sha256", "judge_model", "judge_reasoning_effort", "correctness_version")
    reasons = [f"{k}가 다름" for k in keys if len({s["run"][k] for s in summaries}) > 1]
    if len({s["metrics"]["n"] for s in summaries}) > 1:
        reasons.append("채점한 문항 수가 다름")
    if any(s["metrics"]["errors"] for s in summaries):
        reasons.append("오류로 빠진 문항이 있음")
    return reasons
