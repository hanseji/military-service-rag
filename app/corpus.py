"""국가법령정보센터에서 병역 법령을 받아 조문 단위로 저장한다 (data/processed/articles.jsonl).

사용법: python -m app.corpus
다시 받아도 같은 결과가 나오게 법령 버전(lsiSeq, 시행일)을 고정한다. 부칙은 뺀다.
"""
import re

import requests
from bs4 import BeautifulSoup

from app.config import ARTICLES, RAW_DIR
from app.jsonl import write_jsonl

# 2026-12-30 기준 현행 법령
LAWS = [
    {"key": "act", "name": "병역법", "lsiSeq": "286867", "efYd": "20261210"},
    {"key": "decree", "name": "병역법 시행령", "lsiSeq": "292563", "efYd": "20261210"},
    {"key": "rule", "name": "병역법 시행규칙", "lsiSeq": "291527", "efYd": "20261029"},
]
URL = ("https://www.law.go.kr/LSW/lsInfoR.do?lsiSeq={lsiSeq}&chrClsCd=010202"
       "&urlMode=lsInfoP&efYd={efYd}&ancYnChk=0")

ARTICLE_RE = re.compile(r"^제(\d+)조(?:의(\d+))?\s*\((.*?)\)")
# 개정 이력은 검색에 방해가 되어 지운다. 대괄호 안에 꺾쇠가 들어 있기도 해서 꺾쇠부터 지운다.
DATE_NOTE_RE = re.compile(r"<[^<>]*\d{4}\. ?\d+\. ?\d+\.[^<>]*>")      # <개정 2009. 6. 9.>
HISTORY_NOTE_RE = re.compile(r"\[(?:본조신설|전문개정|제목개정|종전|제\d+조(?:의\d+)?에서 이동)[^\]]*\]")
DELETED_RE = re.compile(r"^\S{0,5}\s*삭제$")                              # "② 삭제", "3. 삭제"
FRACTION_RE = re.compile(r"\\frac\{(.*?)\}\{(.*?)\}\s*\\times")


def download(law: dict) -> str:
    path = RAW_DIR / f"{law['key']}-{law['lsiSeq']}-{law['efYd']}.html"
    if not path.exists():
        response = requests.get(URL.format(**law), timeout=60, headers={"User-Agent": "Mozilla/5.0"})
        response.raise_for_status()
        response.encoding = "utf-8"
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(response.text, encoding="utf-8")
    return path.read_text(encoding="utf-8")


def clean(text: str) -> str:
    text = HISTORY_NOTE_RE.sub("", DATE_NOTE_RE.sub("", text))
    return re.sub(r"\s+", " ", text).strip()


def image_text(alt: str) -> str:
    """계산식과 표는 이미지로 들어 있고 내용은 alt에 있다. 계산식의 LaTeX는 읽기 쉬운 식으로 바꾼다."""
    return " " + FRACTION_RE.sub(r"(\1) ÷ \2 ×", re.sub(r"@@/?LATEX@@", "", alt))


def parse(law: dict, html: str) -> list[dict]:
    articles = []
    for group in BeautifulSoup(html, "lxml").select("div.pgroup"):
        title = group.select_one("p.gtit")
        if title and clean(title.get_text(" ")).startswith("부칙"):
            break
        content = group.select_one("div.lawcon")
        if title or not content:
            continue
        for img in content.select("img[src*=flDownload]"):
            img.replace_with(image_text(img["alt"]))
        paragraphs = [text for p in content.find_all("p") if (text := clean(p.get_text("")))]
        match = ARTICLE_RE.match(paragraphs[0]) if paragraphs else None
        if not match:
            continue
        number, branch, name = match.groups()
        paragraphs[0] = paragraphs[0][match.end():].strip()
        paragraphs = [p for p in paragraphs if p and not DELETED_RE.match(p)]
        if not paragraphs:
            continue  # 삭제된 조문
        suffix = f"의{branch}" if branch else ""
        articles.append({
            "id": f"{law['key']}-{number}{suffix}",
            "law": law["name"],
            "article": f"제{number}조{suffix}",   # 예: 제38조의2
            "title": name,
            "paragraphs": paragraphs,
        })
    return articles


def main():
    articles = []
    for law in LAWS:
        parsed = parse(law, download(law))
        chars = sum(len(" ".join(a["paragraphs"])) for a in parsed)
        print(f"{law['name']}: 조문 {len(parsed)}개, {chars:,}자")
        articles += parsed
    write_jsonl(ARTICLES, articles)


if __name__ == "__main__":
    main()
