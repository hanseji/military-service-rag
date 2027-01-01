"""설정. 값은 환경 변수나 .env에서 읽는다."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _env(name: str, default: str = "") -> str:
    """`JUDGE_MODEL=`처럼 비어 있는 값도 기본값으로 바꾼다."""
    return os.getenv(name) or default


def _choice(name: str, *allowed: str) -> str:
    """정해진 값 중 하나. 첫 번째가 기본값이다. 오타를 넘기면 다른 설정으로 돌면서도 알 수 없어 바로 멈춘다."""
    value = _env(name, allowed[0])
    if value not in allowed:
        raise ValueError(f"{name}={value}: {', '.join(allowed)} 중 하나로 적으세요.")
    return value


# 엘리스 ML API는 모델마다 주소가 다르다.
LLM_BASE_URL = _env("LLM_BASE_URL")
LLM_API_KEY = _env("LLM_API_KEY")
LLM_MODEL = _env("LLM_MODEL")

EMBED_BASE_URL = _env("EMBED_BASE_URL", LLM_BASE_URL)
EMBED_API_KEY = _env("EMBED_API_KEY", LLM_API_KEY)
EMBED_MODEL = _env("EMBED_MODEL")

JUDGE_BASE_URL = _env("JUDGE_BASE_URL", LLM_BASE_URL)
JUDGE_API_KEY = _env("JUDGE_API_KEY", LLM_API_KEY)
JUDGE_MODEL = _env("JUDGE_MODEL", LLM_MODEL)

# 답변 모델이 장애일 때 서버가 대신 부르는 모델. 비우면 쓰지 않는다.
FALLBACK_BASE_URL = _env("FALLBACK_BASE_URL", LLM_BASE_URL)
FALLBACK_API_KEY = _env("FALLBACK_API_KEY", LLM_API_KEY)
FALLBACK_MODEL = _env("FALLBACK_MODEL")

LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "10"))      # 초. 서버의 답변과 임베딩에 쓴다. 보통 한 번에 2초 안에 끝난다.
CHUNK_STRATEGY = _choice("CHUNK_STRATEGY", "article", "fixed")
SEARCH_MODE = _choice("SEARCH_MODE", "hybrid", "dense")
QUERY_REWRITE = _choice("QUERY_REWRITE", "on", "off") == "on"   # 질문을 법령 용어로 바꿔 함께 검색한다
RERANK_CANDIDATES = int(_env("RERANK_CANDIDATES", "20"))   # LLM이 순위를 다시 매길 후보 수. 0이면 하지 않는다
TOP_K = int(_env("TOP_K", "5"))
MIN_SCORE = float(_env("MIN_SCORE", "0.35"))        # 검색 점수가 모두 이보다 낮으면 답변 모델을 부르지 않고 거절한다
# none | low | medium | high | xhigh. API 기본값은 medium이고 추론 토큰도 과금된다.
# 답변은 근거를 옮겨 쓰는 작업이라 none, Judge는 사실을 대조해야 해서 low.
REASONING_EFFORT = _env("REASONING_EFFORT", "none")
JUDGE_REASONING_EFFORT = _env("JUDGE_REASONING_EFFORT", "low")

DATA = ROOT / "data"
RAW_DIR = DATA / "raw"
ARTICLES = DATA / "processed" / "articles.jsonl"
INDEX_DIR = DATA / "index"
EMBED_CACHE = DATA / "cache" / "embeddings.jsonl"
TRACE_DIR = DATA / "traces"
USAGE_FILE = DATA / "usage.jsonl"
