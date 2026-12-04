"""테스트 공용 픽스처: 손으로 답을 확인할 수 있는 장난감 KG와 실제 데이터셋."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.dataset import load_dataset  # noqa: E402
from kgpath.env import KGPathEnv  # noqa: E402
from kgpath.kg import KnowledgeGraph  # noqa: E402
from kgpath.questions import Question, QuestionEncoder  # noqa: E402

TOY_TRIPLES = [
    # M1: 감독 D1, 배우 A1·A2, 1999 / M2: 감독 D1, 배우 A1, 2005 / M3: 감독 D2, 배우 A2, 1999
    ("M1", "directed_by", "D1"), ("M1", "starred_actors", "A1"), ("M1", "starred_actors", "A2"),
    ("M1", "release_year", "1999"),
    ("M2", "directed_by", "D1"), ("M2", "starred_actors", "A1"), ("M2", "release_year", "2005"),
    ("M3", "directed_by", "D2"), ("M3", "starred_actors", "A2"), ("M3", "release_year", "1999"),
]


def toy_question(template: str, topic: str, answers: list[str], path: list[str]) -> Question:
    return Question(text=template.replace("<e>", f"[{topic}]"), topic=topic, answers=answers, template=template,
                    qtype="_to_".join(["toy"] + path), path=path)


@pytest.fixture()
def toy():
    """(kg, env). 질문 0~3은 각각 1홉, 2홉, 3홉, 그리고 더 갈 곳이 없어지는 경우를 확인하는 데 쓴다."""
    kg = KnowledgeGraph(TOY_TRIPLES)
    questions = [
        toy_question("who directed <e>", "M1", ["D1"], ["directed_by"]),
        toy_question("other movies by the director of <e>", "M1", ["M2"], ["directed_by", "directed_by^-1"]),
        toy_question("years of other movies with the actors of <e>", "M1", ["1999", "2005"],
                     ["starred_actors", "starred_actors^-1", "release_year"]),
        toy_question("who directed <e>", "M3", ["D2"], ["directed_by"]),
    ]
    return kg, KGPathEnv(kg, questions, QuestionEncoder(questions))


@pytest.fixture(scope="session")
def data():
    return load_dataset()
