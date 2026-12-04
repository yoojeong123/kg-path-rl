"""공개 영화 지식베이스에서 소규모 지식그래프(KG)를 추출해 data/kg_triples.tsv 로 저장한다.

원본: MetaQA 데이터셋의 kb.txt (WikiMovies 기반, 영화 약 1.6만 편, CC BY 3.0)
      https://github.com/yuyuz/MetaQA

추출 규칙 (모두 결정적이라 다시 실행해도 같은 KG가 나온다)
  1. 관계 5종만 사용: directed_by, written_by, starred_actors, has_genre, release_year
  2. 후보 영화: 감독 1명 이상, 작가 1명 이상, 배우 2명 이상, 장르 1개 이상, 개봉 연도가 정확히 1개
     (연도가 여러 개인 항목은 동명 영화가 합쳐진 것이므로 제외. 제목이 인물·연도 이름과 겹치는 영화도 제외)
  3. 허브 인물: 후보 영화에 가장 많이 참여한 인물 상위 NUM_HUBS명
  4. 허브 인물이 MIN_HUBS명 이상 참여한 영화만 선택 -> 서로 촘촘히 연결된 소규모 KG

사용법
    python scripts/build_kg.py                 # kb.txt 를 GitHub 미러에서 내려받아 추출
    python scripts/build_kg.py --kb path/kb.txt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

KB_URL = "https://raw.githubusercontent.com/tiantiangao7/kalm-qa/master/metaqa/original/kb.txt"
KB_SHA256 = "9b4d3b3066266075ad1577b4beed68e6e112e76e1a29ed2cb00a2896d2b792af"

PERSON_RELATIONS = ["directed_by", "written_by", "starred_actors"]
KEEP_RELATIONS = PERSON_RELATIONS + ["has_genre", "release_year"]
NUM_HUBS = 55
MIN_HUBS = 2


def load_kb(path: Path) -> dict[str, dict[str, set[str]]]:
    """kb.txt(subject|relation|object)를 영화 -> 관계 -> 값 집합으로 읽는다."""
    movies: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    with open(path, encoding="utf-8") as f:
        for line in f:
            head, relation, tail = line.rstrip("\n").split("|")
            if relation in KEEP_RELATIONS:
                movies[head][relation].add(tail)
    return movies


def select_movies(movies: dict[str, dict[str, set[str]]]) -> tuple[list[str], list[str]]:
    values = {v for attrs in movies.values() for vals in attrs.values() for v in vals}
    candidates = {
        title: attrs for title, attrs in movies.items()
        if len(attrs["directed_by"]) >= 1 and len(attrs["written_by"]) >= 1 and len(attrs["starred_actors"]) >= 2
        and len(attrs["has_genre"]) >= 1 and len(attrs["release_year"]) == 1 and title not in values
    }
    appears_in: dict[str, set[str]] = defaultdict(set)      # 인물 -> 참여한 후보 영화
    for title, attrs in candidates.items():
        for relation in PERSON_RELATIONS:
            for person in attrs[relation]:
                appears_in[person].add(title)
    hubs = sorted(appears_in, key=lambda p: (-len(appears_in[p]), p))[:NUM_HUBS]
    hub_set = set(hubs)
    selected = sorted(
        title for title, attrs in candidates.items()
        if len(hub_set & set().union(*(attrs[r] for r in PERSON_RELATIONS))) >= MIN_HUBS
    )
    return selected, hubs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kb", type=Path, default=None, help="kb.txt 경로 (없으면 내려받는다)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "kg_triples.tsv")
    args = ap.parse_args()

    kb_path = args.kb
    if kb_path is None:
        kb_path = ROOT / "data" / "raw" / "kb.txt"
        if not kb_path.exists():
            kb_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"kb.txt 내려받는 중: {KB_URL}")
            urllib.request.urlretrieve(KB_URL, kb_path)
    digest = hashlib.sha256(kb_path.read_bytes()).hexdigest()
    if digest != KB_SHA256:
        sys.exit(f"kb.txt 체크섬이 예상과 다릅니다: {digest}")

    movies = load_kb(kb_path)
    selected, hubs = select_movies(movies)
    triples = sorted((title, relation, value) for title in selected for relation in KEEP_RELATIONS
                     for value in movies[title][relation])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for triple in triples:
            f.write("\t".join(triple) + "\n")

    entities = {t[0] for t in triples} | {t[2] for t in triples}
    print(f"원본 영화 {len(movies)}편 -> 선택 {len(selected)}편")
    print(f"엔티티 {len(entities)}개, 트리플 {len(triples)}개 -> {args.out}")
    for relation in KEEP_RELATIONS:
        print(f"  {relation:15s} {sum(t[1] == relation for t in triples):5d}")
    print("허브 인물 예:", ", ".join(hubs[:10]))


if __name__ == "__main__":
    main()
