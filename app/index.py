"""색인: 청크 목록, 임베딩 행렬, BM25.

청크가 수백 개뿐이라 벡터 DB 없이 numpy로 전부 비교한다.
"""
import hashlib
import json
import math
from collections import Counter, defaultdict

import numpy as np
from kiwipiepy import Kiwi

from app import config
from app.chunking import Chunk, build_chunks
from app.jsonl import read_jsonl, write_jsonl
from app.llm import embed

_kiwi = Kiwi()
KEEP_TAGS = {"NNG", "NNP", "NR", "VV", "VA", "XR", "SN", "SL", "SH"}
RRF_K = 60  # Reciprocal Rank Fusion 논문(Cormack et al., 2009)의 기본값


def tokenize(text: str) -> list[str]:
    """명사, 동사와 형용사 어간, 숫자, 외국어만 남긴다. 띄어쓰기로 자르면 '업체의'와 '업체'가 다른 단어가 된다."""
    return [t.form for t in _kiwi.tokenize(text) if t.tag in KEEP_TAGS]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.n_docs = len(docs)
        lengths = np.array([len(doc) for doc in docs], dtype=np.float32)
        self.length_penalty = k1 * (1 - b + b * lengths / lengths.mean())
        self.postings = defaultdict(list)  # 단어 -> [(문서 번호, 빈도)]
        for i, doc in enumerate(docs):
            for word, count in Counter(doc).items():
                self.postings[word].append((i, count))

    def scores(self, query: list[str]) -> np.ndarray:
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for word in set(query) & self.postings.keys():
            doc_ids, counts = map(np.array, zip(*self.postings[word], strict=True))
            idf = math.log(1 + (self.n_docs - len(doc_ids) + 0.5) / (len(doc_ids) + 0.5))
            scores[doc_ids] += idf * counts * (self.k1 + 1) / (counts + self.length_penalty[doc_ids])
        return scores


def ranks(scores: np.ndarray) -> np.ndarray:
    """점수가 가장 높은 문서가 1위."""
    result = np.empty(len(scores), dtype=np.int64)
    result[np.argsort(-scores)] = np.arange(1, len(scores) + 1)
    return result


def fingerprint(chunks: list[Chunk]) -> dict:
    """색인을 만든 조건. 법령, 청킹 코드, 임베딩 모델 중 하나라도 바뀌면 값이 달라진다."""
    texts = "\n".join(c.text for c in chunks)
    return {"embed_model": config.EMBED_MODEL, "chunks_sha256": hashlib.sha256(texts.encode()).hexdigest()}


class Index:
    def __init__(self, strategy: str):
        self.strategy = strategy
        self.chunks = build_chunks(strategy)
        folder = config.INDEX_DIR / strategy
        meta = folder / "meta.json"
        if not meta.exists() or json.loads(meta.read_text(encoding="utf-8")) != fingerprint(self.chunks):
            raise RuntimeError(f"색인이 없거나 지금 설정과 맞지 않습니다. python -m app.ingest --strategy {strategy}")
        self.embeddings = np.load(folder / "embeddings.npy")
        self.bm25 = BM25(read_jsonl(folder / "tokens.jsonl"))

    def _scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """청크마다의 (코사인 유사도, BM25 점수)."""
        return self.embeddings @ embed([query])[0], self.bm25.scores(tokenize(query))

    def search(self, query: str, k: int, mode: str) -> list[tuple[Chunk, float]]:
        """mode: dense(임베딩) | hybrid(임베딩과 BM25의 순위를 RRF로 합침).

        점수는 어느 방식이든 코사인 유사도로 돌려준다. MIN_SCORE와 비교할 척도를 하나로 두기 위해서다.
        """
        similarity, keyword = self._scores(query)
        if mode == "dense":
            order = np.argsort(-similarity)
        else:
            # 질문의 단어가 하나도 없는 문서에는 키워드 순위 점수를 주지 않는다
            keyword_part = np.where(keyword > 0, 1 / (RRF_K + ranks(keyword)), 0)
            order = np.argsort(-(1 / (RRF_K + ranks(similarity)) + keyword_part))
        return [(self.chunks[i], float(similarity[i])) for i in order[:k]]

    def top_hits_agree(self, query: str) -> bool:
        """임베딩과 BM25가 같은 청크를 1위로 꼽는지. 그러면 그 조문이 정답일 가능성이 높다."""
        similarity, keyword = self._scores(query)
        return bool(keyword.max() > 0 and keyword.argmax() == similarity.argmax())

    def keyword_search(self, query: str, k: int) -> list[tuple[Chunk, float]]:
        """임베딩 API 없이 BM25로만 찾는다. 점수도 BM25라 MIN_SCORE와 비교할 수 없다."""
        scores = self.bm25.scores(tokenize(query))
        return [(self.chunks[i], float(scores[i])) for i in np.argsort(-scores)[:k] if scores[i] > 0]


def build_index(strategy: str) -> int:
    chunks = build_chunks(strategy)
    folder = config.INDEX_DIR / strategy
    folder.mkdir(parents=True, exist_ok=True)
    # meta.json은 완성 표시다. 먼저 지우고 마지막에 써서, 도중에 멈춘 색인을 쓰지 않게 한다.
    (folder / "meta.json").unlink(missing_ok=True)
    np.save(folder / "embeddings.npy", embed([c.text for c in chunks]))
    # 형태소 분석은 수십 초가 걸려서 서버를 켤 때마다 하지 않고 여기서 저장해 둔다
    write_jsonl(folder / "tokens.jsonl", (tokenize(c.text) for c in chunks))
    (folder / "meta.json").write_text(json.dumps(fingerprint(chunks), indent=2), encoding="utf-8")
    return len(chunks)
