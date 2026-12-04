"""소규모 KG 위에서 1~3홉 질문을 생성해 data/questions_*.jsonl 로 저장한다.

생성 방법
  1. 질문 유형(kgpath/questions.py)마다, 정답 경로를 따라갔을 때 답이 하나 이상 나오는 토픽 엔티티를 모두 찾는다.
  2. 유형별로 (유형, 토픽) 쌍을 최대 MAX_PER_TYPE 개까지 무작위로 고른 뒤 train/valid/test = 70/10/20 으로 나눈다.
     -> test의 (유형, 토픽) 조합은 학습 때 본 적이 없다.
  3. train/valid/test 질문은 유형별 템플릿 앞 3개 중 하나로, test_new 는 test와 같은 (유형, 토픽)을
     학습에 쓰지 않은 마지막 템플릿(새 표현)으로 문장을 만든다.

정답은 환경과 같은 규칙으로 경로를 실행해 얻으므로(KnowledgeGraph.follow) 라벨 잡음이 없다.

사용법:  python scripts/make_questions.py [--seed 0]
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.kg import KnowledgeGraph  # noqa: E402
from kgpath.questions import QUESTION_TYPES, Question, mask_template, save_questions  # noqa: E402

MAX_PER_TYPE = 120
SPLIT = (0.7, 0.1, 0.2)   # train, valid, test


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kg", type=Path, default=ROOT / "data" / "kg_triples.tsv")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    kg = KnowledgeGraph.load(args.kg)
    rng = random.Random(args.seed)
    sets: dict[str, list[Question]] = {"train": [], "valid": [], "test": [], "test_new": []}

    def make(qtype, topic: int, template: str) -> Question:
        answers = kg.follow(topic, [kg.action_id[r] for r in qtype.path])
        name = kg.entities[topic]
        return Question(text=template.replace("{e}", f"[{name}]"), topic=name,
                        answers=sorted(kg.entities[a] for a in answers), template=mask_template(template),
                        qtype=qtype.name, path=list(qtype.path))

    for qtype in QUESTION_TYPES:
        path = [kg.action_id[r] for r in qtype.path]
        topics = [e for e in range(len(kg.entities)) if kg.follow(e, path)]
        rng.shuffle(topics)
        topics = topics[:MAX_PER_TYPE]
        n_train = round(SPLIT[0] * len(topics))
        n_valid = round(SPLIT[1] * len(topics))
        parts = {"train": topics[:n_train], "valid": topics[n_train:n_train + n_valid],
                 "test": topics[n_train + n_valid:]}
        seen, unseen = qtype.templates[:-1], qtype.templates[-1]
        for split, members in parts.items():
            for topic in members:
                sets[split].append(make(qtype, topic, rng.choice(seen)))
        for topic in parts["test"]:
            sets["test_new"].append(make(qtype, topic, unseen))

    for split, questions in sets.items():
        save_questions(questions, args.out_dir / f"questions_{split}.jsonl")
        hops = Counter(q.hops for q in questions)
        print(f"{split:9s} {len(questions):5d}문항  (1홉 {hops[1]}, 2홉 {hops[2]}, 3홉 {hops[3]})")


if __name__ == "__main__":
    main()
