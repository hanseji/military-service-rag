"""법령 수집부터 색인까지. 사용법: python -m app.ingest [--strategy article|fixed|all]"""
import argparse

from app import config, corpus
from app.chunking import STRATEGIES
from app.index import build_index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="all", choices=[*STRATEGIES, "all"])
    args = parser.parse_args()
    if not config.ARTICLES.exists():
        corpus.main()
    for strategy in STRATEGIES if args.strategy == "all" else [args.strategy]:
        print(f"{strategy}: 청크 {build_index(strategy)}개 색인 완료 ({config.EMBED_MODEL})")


if __name__ == "__main__":
    main()
