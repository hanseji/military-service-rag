"""LLM Judge. 답변의 정확성과 근거 충실성을 채점한다.

몇 점인지 묻지 않고 "이 사실이 답에 있는가"처럼 예/아니오로 답할 질문만 한다. 통과 여부와 점수는 코드가 정한다.
"""
from pydantic import BaseModel, ConfigDict, ValidationError

from app import config
from app.llm import chat

# 프롬프트를 고치면 그 버전을 올린다. 둘로 나눠야 바뀐 쪽만 다시 채점할 수 있다.
CORRECTNESS_VERSION = "v2"
GROUNDEDNESS_VERSION = "v3"
MAX_ATTEMPTS = 2  # 형식 오류 시 한 번 재시도

CORRECTNESS = """당신은 법령 QA 시스템의 답변을 채점하는 평가자입니다.
[필수 사실]의 번호마다 그 사실이 [답변]에 같은 의미로 들어 있는지 판정합니다.
- 표현이 달라도 의미가 같으면 covered=true. 예: "2년 2개월" = "26개월".
- 필수 사실이 질문보다 넓게 적혀 있으면 질문한 경우만 맞아도 covered=true. 예: 사실이 "질병이나 재난이면 연기된다"이고 질문이 질병만 물었으면 재난은 빠져도 됩니다.
- 숫자, 기간, 주체(누가), 조건이 하나라도 다르면 covered=false.
- 답변이 [참고 조문]과 반대되는 내용을 담고 있으면 contradiction=true. 필수 사실에 없는 내용이라도 조문과 어긋나면 해당합니다.
- 다른 경우나 예외를 말하지 않은 것, "제시된 근거에 없다"고 밝힌 것은 contradiction이 아닙니다.
JSON으로만 답합니다:
{"facts": [{"number": 필수 사실 번호, "evidence": "답변에서 해당 부분 인용 또는 빈 문자열", "covered": true|false}],
 "contradiction_detail": "모순되는 내용 또는 빈 문자열", "contradiction": true|false}"""

GROUNDEDNESS = """당신은 답변이 근거 문서에 없는 내용을 지어냈는지 검사하는 평가자입니다.
[답변]을 사실 주장 단위로 나눕니다. 주장마다 관련된 구절을 [근거]에서 모두 찾아 evidence에 옮겨 적은 뒤 판정합니다.
- 근거에 적혀 있거나 근거의 여러 구절을 합치면 바로 나오는 내용이면 supported=true. 표현이 달라도 의미가 같으면 해당합니다.
- 답변은 [질문]의 상황에 맞춰 쓴 것입니다. 근거에 있는 조건이나 예외를 적지 않았을 뿐이면 supported=true. 빠뜨린 내용은 이 지표에서 보지 않습니다.
- 숫자, 기간, 주체, 조건이 근거와 다르거나 근거에 없는 내용을 더했으면 supported=false. 일반 상식으로 맞는 말이어도 해당합니다.
- 인용 번호 표기([1] 등)나 "근거에 없다"는 진술 자체는 주장으로 세지 않습니다.
JSON으로만 답합니다:
{"claims": [{"claim": "...", "evidence": "근거의 해당 구절 또는 빈 문자열", "supported": true|false}]}"""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fact(Strict):
    number: int
    evidence: str
    covered: bool


class CorrectnessOutput(Strict):
    facts: list[Fact]
    contradiction_detail: str
    contradiction: bool


class Claim(Strict):
    claim: str
    evidence: str
    supported: bool


class GroundednessOutput(Strict):
    claims: list[Claim]


def describe() -> dict:
    """채점 조건. 하나라도 다르면 점수를 직접 비교할 수 없다."""
    return {"judge_model": config.JUDGE_MODEL, "judge_reasoning_effort": config.JUDGE_REASONING_EFFORT,
            "correctness_version": CORRECTNESS_VERSION, "groundedness_version": GROUNDEDNESS_VERSION}


def _ask(system: str, user: str, output: type[Strict]):
    """Judge의 답을 output 형식으로 돌려준다. 두 번 모두 형식이 깨지면 None."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    for _ in range(MAX_ATTEMPTS):
        raw, _usage = chat(messages, schema=output.model_json_schema(), judge=True)
        try:
            return output.model_validate_json(raw or "")
        except ValidationError:
            continue
    return None


def correctness(question: str, answer: str, must_include: list[str], reference: str) -> dict | None:
    """필수 사실을 모두 담고 조문과 모순이 없으면 pass. 채점에 실패하면 None."""
    facts = "\n".join(f"{i}. {fact}" for i, fact in enumerate(must_include, 1))
    out = _ask(CORRECTNESS, f"[질문]\n{question}\n\n[필수 사실]\n{facts}\n\n"
                            f"[참고 조문]\n{reference}\n\n[답변]\n{answer}", CorrectnessOutput)
    if out is None:
        return None
    missed = {f.number for f in out.facts if not f.covered}   # 같은 번호를 두 번 판정했다면 엄격한 쪽을 따른다
    covered = {f.number for f in out.facts} - missed
    required = set(range(1, len(must_include) + 1))
    return {"pass": required <= covered and not out.contradiction, **out.model_dump()}


def groundedness(question: str, answer: str, evidence: list[str]) -> dict | None:
    """답의 주장 중 인용한 근거로 뒷받침되는 비율. 채점에 실패하면 None."""
    out = _ask(GROUNDEDNESS, f"[질문]\n{question}\n\n[근거]\n" + "\n\n".join(evidence)
               + f"\n\n[답변]\n{answer}", GroundednessOutput)
    if out is None:
        return None
    unsupported = [c.claim for c in out.claims if not c.supported]
    return {"score": 1 - len(unsupported) / len(out.claims) if out.claims else None, "unsupported": unsupported}
