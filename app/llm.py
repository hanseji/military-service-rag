"""엘리스 ML API(OpenAI 호환) 호출: 임베딩, 답변, Judge."""
import hashlib
import threading
import time
from functools import cache

import numpy as np
import openai
from openai import AsyncOpenAI, OpenAI

from app import config
from app.jsonl import append_jsonl, read_jsonl
from app.usage import record_usage

EMBED_BATCH = 64
EVAL_TIMEOUT = 120  # 초. 평가는 사용자가 기다리지 않아 넉넉히 준다.
# 예비 모델로 넘어갈 오류. 400(잘못된 요청)은 모델을 바꿔도 해결되지 않아 넣지 않는다.
TRANSIENT_ERRORS = (openai.APIConnectionError, openai.InternalServerError, openai.RateLimitError)
_cache_lock = threading.Lock()


@cache
def _client(cls, base_url: str, api_key: str, timeout: float, max_retries: int):
    if not api_key:
        raise RuntimeError("API 키가 없습니다. .env.example을 참고해 .env를 만드세요.")
    return cls(base_url=base_url or None, api_key=api_key, timeout=timeout, max_retries=max_retries)


# ---- 임베딩 ----
@cache
def embedding_cache() -> dict[str, np.ndarray]:
    if not config.EMBED_CACHE.exists():
        return {}
    return {row["k"]: np.array(row["v"], dtype=np.float32) for row in read_jsonl(config.EMBED_CACHE)}


def _embed_missing(texts: dict[str, str]):
    """캐시에 없는 글(키 -> 글)만 API로 임베딩해 캐시에 더한다."""
    api = _client(OpenAI, config.EMBED_BASE_URL, config.EMBED_API_KEY, config.LLM_TIMEOUT, max_retries=1)
    keys = list(texts)
    for start in range(0, len(keys), EMBED_BATCH):
        batch = keys[start:start + EMBED_BATCH]
        response = api.embeddings.create(model=config.EMBED_MODEL, input=[texts[k] for k in batch])
        record_usage("embedding", config.EMBED_MODEL, response.usage.prompt_tokens, 0)
        new = [{"k": k, "v": d.embedding} for k, d in zip(batch, response.data)]
        append_jsonl(config.EMBED_CACHE, new)
        embedding_cache().update({row["k"]: np.array(row["v"], dtype=np.float32) for row in new})


def embed(texts: list[str]) -> np.ndarray:
    """길이가 1인 임베딩 행렬. 내적이 곧 코사인 유사도다. 같은 글은 디스크 캐시에서 읽어 다시 과금하지 않는다."""
    keys = [hashlib.sha1(f"{config.EMBED_MODEL}\n{t}".encode()).hexdigest() for t in texts]
    with _cache_lock:   # 여러 스레드가 처음에 함께 부르면 캐시 파일을 각자 읽는다
        cached = embedding_cache()
    if missing := {k: t for k, t in zip(keys, texts) if k not in cached}:
        _embed_missing(missing)
    vectors = np.stack([cached[k] for k in keys])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# ---- 답변과 Judge ----
def _request(messages: list[dict], reasoning_effort: str, schema: dict | None) -> dict:
    """엘리스 API는 지원 목록에 없는 매개변수를 400으로 거절한다. seed도 목록에 없어서 보내지 않는다."""
    request = {"messages": messages, "reasoning_effort": reasoning_effort}
    if reasoning_effort == "none":   # 추론을 켜면 temperature를 받지 않는다
        request["temperature"] = 0.0
    if schema:   # 출력 형식을 API가 강제한다
        request["response_format"] = {"type": "json_schema", "json_schema": {
            "name": schema["title"], "strict": True, "schema": schema}}
    return request


def _record(purpose: str, model: str, usage, started: float) -> dict:
    details = usage.prompt_tokens_details
    record_usage(purpose, model, usage.prompt_tokens, usage.completion_tokens,
                 (details and details.cached_tokens) or 0)
    return {"model": model, "llm_latency_s": round(time.time() - started, 2),
            "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens}


def chat(messages: list[dict], schema: dict | None = None, judge: bool = False) -> tuple[str, dict]:
    """평가용 동기 호출. (응답, 사용량)을 돌려준다."""
    if judge:
        base_url, api_key, model = config.JUDGE_BASE_URL, config.JUDGE_API_KEY, config.JUDGE_MODEL
        reasoning_effort = config.JUDGE_REASONING_EFFORT
    else:
        base_url, api_key, model = config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL
        reasoning_effort = config.REASONING_EFFORT
    api = _client(OpenAI, base_url, api_key, EVAL_TIMEOUT, max_retries=3)
    started = time.time()
    response = api.chat.completions.create(model=model, **_request(messages, reasoning_effort, schema))
    usage = _record("judge" if judge else "answer", response.model, response.usage, started)
    return response.choices[0].message.content, usage


async def _create(messages: list[dict], schema: dict | None = None, **options):
    """서버용 비동기 호출. 답변 모델이 일시 장애면 예비 모델을 부른다. (응답, 예비 모델을 썼는지)를 돌려준다."""
    request = _request(messages, config.REASONING_EFFORT, schema) | options
    api = _client(AsyncOpenAI, config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_TIMEOUT, max_retries=1)
    try:
        return await api.chat.completions.create(model=config.LLM_MODEL, **request), False
    except TRANSIENT_ERRORS:
        if not config.FALLBACK_MODEL:
            raise
    api = _client(AsyncOpenAI, config.FALLBACK_BASE_URL, config.FALLBACK_API_KEY, config.LLM_TIMEOUT, max_retries=1)
    return await api.chat.completions.create(model=config.FALLBACK_MODEL, **request), True


async def achat(messages: list[dict], schema: dict | None = None) -> tuple[str, dict]:
    started = time.time()
    response, is_fallback = await _create(messages, schema)
    usage = _record("answer", response.model, response.usage, started)
    return response.choices[0].message.content, {**usage, "fallback": is_fallback}


async def achat_stream(messages: list[dict]):
    """글 조각(str)을 차례로 내보내고 마지막에 사용량(dict)을 내보낸다."""
    started = time.time()
    stream, is_fallback = await _create(messages, stream=True)
    async for chunk in stream:
        if chunk.choices:
            if text := chunk.choices[0].delta.content:
                yield text
        elif chunk.usage:   # 엘리스 API는 마지막 조각에 choices 없이 usage만 보낸다
            yield {**_record("answer", chunk.model, chunk.usage, started), "fallback": is_fallback}
