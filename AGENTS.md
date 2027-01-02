# AGENTS.md

사람과 AI 에이전트가 함께 지키는 작업 규칙. 프로젝트 설명은 README.md에 있다.

## 명령어

```bash
pip install -r requirements.txt pytest ruff

# 무료
pytest -q
ruff check                                 # 코드 규칙과 복잡도 검사. 기준은 pyproject.toml
python -m eval.compare <run1> <run2>       # 두 평가 결과 비교
python -m app.usage                        # 지금까지 쓴 토큰과 비용

# 유료
python -m app.ingest                       # 색인 만들기
uvicorn app.main:app                       # API 서버
python -m eval.retrieval                   # 검색만 평가
python -m eval.run --name <run>            # 답변까지 평가
python -m eval.rejudge <run> ...           # 저장된 답을 다시 채점. 정답이나 Judge를 고친 뒤에 쓴다
python -m eval.judge_test --name <run>     # Judge 시험. Judge 버전을 올리면 다시 한다
```

나머지 명령은 각 파일 맨 위에 사용법이 있다.
유료 명령은 예상 비용을 말하고 사람의 승인을 받은 뒤 실행한다. 한 번에 하나만 실행한다. 둘이 함께 쓰면 사용량 기록이 깨진다.

## 구조

- `app/`: 수집(`corpus`) → 청킹(`chunking`) → 색인(`index`) → 답변(`rag`) → API(`main`)
- `eval/`: 문항(`*.jsonl`), 채점(`run`, `judge`, `metrics`), 비교(`compare`, `gate`, `human`, `no_rag`)
- `app/`은 `eval/`을 import하지 않는다.

## 코드

- 지금 필요한 것만 만든다. 쓰지 않는 함수, 설정, 분기는 지운다.
- 같은 코드가 두 번 나오면 기존 함수를 쓰거나 하나로 합친다. JSONL은 `app/jsonl.py`로 읽고 쓴다.
- 이름은 줄이지 않고 뜻이 드러나게 짓는다. 짧은 이름은 한두 줄짜리 반복문에서만 쓴다.
- 주석은 코드만 봐서는 모르는 이유만 짧게 적는다.
- 오류를 조용히 넘기지 않는다. 대체 경로를 썼으면 결과에 남긴다.
- 설정은 `app/config.py`에서만 읽는다. 추가하면 `.env.example`도 고친다.
- `.env`는 읽거나 출력하지 않는다. 키를 코드, 로그, 커밋에 남기지 않는다.
- 사용자 질문은 `RAG._messages`를 거쳐서만 프롬프트에 넣는다.
- 답을 내보낼지는 `RAG._verify_answer`에서만 정한다.
- `data/processed/articles.jsonl`은 손으로 고치지 않는다. `app/corpus.py`를 고쳐 다시 만든다.

## 테스트

- 새 동작과 고친 버그는 `tests/test_offline.py`에 테스트를 넣는다.
- 테스트에서는 실제 API를 부르지 않는다.

## 평가

- 설정은 `dev`와 `unanswerable`로 고르고 `check`로 확인한다. `check`와 `edge` 결과를 보고 설정을 고치지 않는다.
- `gold`는 설정을 모두 정한 뒤 개선 전 설정과 최종 설정으로 한 번씩만 돌린다. 그 뒤에는 설정을 바꾸지 않는다.
- 채점한 뒤 정답이 법령과 다른 것을 찾으면 고치고 `eval.rejudge`로 모든 run을 다시 채점한다. 무엇을 고쳤고 점수가 어떻게 바뀌었는지 README에 적는다.
- 문항은 법령 원문을 보고 고친다. 모델 답에 맞춰 고치지 않는다.
- 목록을 묻는 문항은 질문에 "모두"를 넣고 정답에 항목을 전부 적는다.
- 같은 답을 다르게 말할 수 있으면 정답에 함께 적는다. 예: "5배를 연장 (25일이라고 말해도 맞음)"
- 실험은 한 번에 한 가지만 바꾼다. 고른 설정은 `app/config.py`의 기본값에 반영한다.
- 프롬프트를 바꾸면 그 프롬프트의 버전(`PROMPT_VERSION`, `CORRECTNESS_VERSION` 등)을 올린다.
- 지표를 바꾸면 `eval/metrics.py`, `eval/gate.py`, README 지표 표를 함께 고친다.
- README의 점수는 해당 run의 `summary.json`에서 옮긴다.

## 문서

- 핵심만 쓴다. 코드에 있는 내용을 README에 되풀이하지 않는다.
- 확인하지 않은 것을 된다고 쓰지 않는다. 결과가 없으면 TBD로 둔다.

## Git

- 한 커밋에는 한 가지 변경만 담는다.
- 커밋하기 전에 `ruff check`와 `pytest -q`를 통과시키고 `git diff --staged`로 비밀 정보가 없는지 본다.
- push는 사람의 승인을 받고 한다. 이미 push한 커밋은 고치지 않는다.

```
type: 무엇을 했는지 (50자 이내)

- 왜 바꿨는지
- 무엇이 달라졌는지
```

type: `feat` 기능, `fix` 버그, `refactor` 동작이 같은 정리, `test` 테스트, `eval` 문항·지표·Judge, `exp` 실험 결과, `docs` 문서, `chore` 설정·의존성·CI

본문은 1~3줄로 쓰고, 제목만으로 충분하면 생략한다. `fix`는 원인을, `exp`는 run 이름과 전후 수치를 꼭 적는다.

```
fix: 중단된 색인을 쓰지 않게 수정

- 색인을 만들다 멈추면 일부만 저장된 파일을 그대로 읽었다
- 마지막에 쓰는 meta.json이 없거나 맞지 않으면 실행을 멈춘다
```
