"""JSONL 파일 읽기와 쓰기."""
import json
import threading
from pathlib import Path

_lock = threading.Lock()


def _lines(rows):
    return (json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(_lines(rows))


def append_jsonl(path: Path, rows):
    """여러 스레드가 함께 써도 줄이 섞이지 않게 잠근다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(_lines(rows))
