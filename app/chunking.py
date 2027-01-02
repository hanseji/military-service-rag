"""조문을 검색 단위(청크)로 자른다.

article: 조문 하나가 청크 하나. 긴 조문은 항(①②...) 경계에서 나누고, 앞에 "[법령명 제N조(제목)]"을 붙인다.
fixed:   비교용으로 남긴 개선 전 방식. 조문 경계를 보지 않고 글자 수로 자른다.

사용법: python -m app.chunking   (전략별 청크 수와 길이)
"""
from dataclasses import dataclass
from itertools import groupby
from statistics import median

from app.config import ARTICLES
from app.jsonl import read_jsonl

FIXED_SIZE = 600      # 글자
FIXED_OVERLAP = 100
ARTICLE_MAX = 1200    # 이보다 긴 조문은 나눈다
CIRCLED = set("①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳")


@dataclass
class Chunk:
    id: str
    text: str                 # 임베딩과 LLM에 들어가는 글
    article_ids: list[str]    # 이 청크에 들어 있는 조문
    label: str                # 사람이 읽는 출처. 예: 병역법 제39조(...)


def load_articles() -> list[dict]:
    return read_jsonl(ARTICLES)


def label(article: dict) -> str:
    return f"{article['law']} {article['article']}({article['title']})"


def split_paragraphs(paragraphs: list[str]) -> list[list[str]]:
    """긴 조문을 항 경계에서 ARTICLE_MAX/2 이상씩 묶는다."""
    if len(" ".join(paragraphs)) <= ARTICLE_MAX:
        return [paragraphs]
    groups, current = [], []
    for paragraph in paragraphs:
        if paragraph[0] in CIRCLED and len(" ".join(current)) > ARTICLE_MAX // 2:
            groups.append(current)
            current = []
        current.append(paragraph)
    return groups + [current]


def chunk_article(articles: list[dict]) -> list[Chunk]:
    return [
        Chunk(id=f"{a['id']}#{i}", text=f"[{label(a)}]\n" + "\n".join(group),
              article_ids=[a["id"]], label=label(a))
        for a in articles
        for i, group in enumerate(split_paragraphs(a["paragraphs"]))
    ]


def chunk_fixed(articles: list[dict]) -> list[Chunk]:
    chunks = []
    for law, group in groupby(articles, key=lambda a: a["law"]):
        text, owners = "", []   # owners[i]는 text의 i번째 글자가 속한 조문
        for a in group:
            piece = f"{a['article']}({a['title']}) " + " ".join(a["paragraphs"]) + "\n"
            text += piece
            owners += [a] * len(piece)
        for start in range(0, len(text), FIXED_SIZE - FIXED_OVERLAP):
            end = start + FIXED_SIZE
            covered = [a for a, _ in groupby(owners[start:end])]
            chunks.append(Chunk(id=f"{law}#{start}", text=text[start:end],
                                article_ids=[a["id"] for a in covered],
                                label=" / ".join(label(a) for a in covered)))
            if end >= len(text):
                break
    return chunks


STRATEGIES = {"article": chunk_article, "fixed": chunk_fixed}


def build_chunks(strategy: str) -> list[Chunk]:
    return STRATEGIES[strategy](load_articles())


if __name__ == "__main__":
    for strategy in STRATEGIES:
        chunks = build_chunks(strategy)
        lengths = [len(c.text) for c in chunks]
        mixed = sum(len(c.article_ids) > 1 for c in chunks)
        print(f"{strategy}: {len(chunks)}개, 길이 중앙값 {median(lengths):.0f}, 최대 {max(lengths)}, "
              f"조문이 둘 이상인 청크 {mixed}개")
