"""질문 유형 정의, 질문 파일 입출력, 질문의 수치 표현(템플릿 id, bag-of-words).

질문 유형 하나는 '정답 관계 경로'와 그 경로를 묻는 영어 문장 템플릿 4개로 이루어진다.
각 유형의 마지막 템플릿은 학습에 쓰지 않고, 처음 보는 표현에 대한 일반화 평가(test_new)에만 쓴다.

에이전트에게 주어지는 것은 질문 문장뿐이다. 유형 이름과 정답 경로는 평가·분석에만 쓴다.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ENT = "<e>"   # 질문 속 토픽 엔티티 자리를 나타내는 토큰


@dataclass(frozen=True)
class QuestionType:
    name: str
    path: tuple[str, ...]        # 정답 관계 경로 (KnowledgeGraph.action_names 의 이름)
    templates: tuple[str, ...]   # {e} 자리에 토픽 엔티티가 들어간다. 마지막 하나는 '새 표현'

    @property
    def hops(self) -> int:
        return len(self.path)


D, W, A, G, Y = "directed_by", "written_by", "starred_actors", "has_genre", "release_year"
D_INV, W_INV, A_INV = f"{D}^-1", f"{W}^-1", f"{A}^-1"

QUESTION_TYPES: tuple[QuestionType, ...] = (
    # ------------------------------------------------------------------ 1홉 (8종)
    QuestionType("movie_to_director", (D,), (
        "who directed {e}", "who is the director of {e}", "{e} was directed by whom",
        "which person directed the film {e}")),
    QuestionType("movie_to_writer", (W,), (
        "who wrote {e}", "who is the writer of {e}", "{e} was written by whom",
        "which person wrote the film {e}")),
    QuestionType("movie_to_actor", (A,), (
        "who starred in {e}", "who are the actors of {e}", "which actors appear in {e}",
        "which people starred in the film {e}")),
    QuestionType("movie_to_genre", (G,), (
        "what is the genre of {e}", "what genre is {e}", "which genre does {e} belong to",
        "the film {e} is of what genre")),
    QuestionType("movie_to_year", (Y,), (
        "when was {e} released", "what is the release year of {e}", "in which year was {e} released",
        "what year was the film {e} released")),
    QuestionType("director_to_movie", (D_INV,), (
        "which movies did {e} direct", "what films were directed by {e}", "list the movies directed by {e}",
        "which films did {e} direct")),
    QuestionType("writer_to_movie", (W_INV,), (
        "which movies did {e} write", "what films were written by {e}", "list the movies written by {e}",
        "which films did {e} write")),
    QuestionType("actor_to_movie", (A_INV,), (
        "which movies did {e} star in", "what films starred {e}", "list the movies starring {e}",
        "which films did {e} star in")),
    # ------------------------------------------------------------------ 2홉 (9종)
    QuestionType("director_to_movie_to_actor", (D_INV, A), (
        "who starred in the movies directed by {e}", "which actors appear in the films directed by {e}",
        "who are the actors of the movies directed by {e}",
        "which actors starred in the films that {e} directed")),
    QuestionType("director_to_movie_to_genre", (D_INV, G), (
        "what are the genres of the movies directed by {e}", "which genres do the films directed by {e} belong to",
        "what genre are the movies directed by {e}",
        "the films that {e} directed are of what genres")),
    QuestionType("director_to_movie_to_year", (D_INV, Y), (
        "when were the movies directed by {e} released", "what are the release years of the films directed by {e}",
        "in which years were the movies directed by {e} released",
        "what years were the films that {e} directed released")),
    QuestionType("actor_to_movie_to_director", (A_INV, D), (
        "who directed the movies starring {e}", "who are the directors of the films starring {e}",
        "the movies starring {e} were directed by whom",
        "which directors directed the films that {e} starred in")),
    QuestionType("actor_to_movie_to_genre", (A_INV, G), (
        "what are the genres of the movies starring {e}", "which genres do the films starring {e} belong to",
        "what genre are the movies starring {e}",
        "the films that {e} starred in are of what genres")),
    QuestionType("actor_to_movie_to_year", (A_INV, Y), (
        "when were the movies starring {e} released", "what are the release years of the films starring {e}",
        "in which years were the movies starring {e} released",
        "what years were the films that {e} starred in released")),
    QuestionType("actor_to_movie_to_actor", (A_INV, A), (
        "who co-starred with {e}", "which actors appear in the movies starring {e}", "who acted together with {e}",
        "which actors starred in the films that {e} starred in")),
    QuestionType("movie_to_director_to_movie", (D, D_INV), (
        "which other movies were directed by the director of {e}", "what other films did the director of {e} direct",
        "list other movies by the director of {e}",
        "which other films share a director with {e}")),
    QuestionType("movie_to_actor_to_movie", (A, A_INV), (
        "which other movies starred the actors of {e}", "what other films did the actors of {e} star in",
        "list other movies with the actors of {e}",
        "which other films share actors with {e}")),
    # ------------------------------------------------------------------ 3홉 (6종)
    QuestionType("movie_to_director_to_movie_to_actor", (D, D_INV, A), (
        "who starred in the other movies by the director of {e}",
        "which actors appear in other films directed by the director of {e}",
        "who are the actors of the other movies directed by the director of {e}",
        "which actors starred in other films that share a director with {e}")),
    QuestionType("movie_to_director_to_movie_to_genre", (D, D_INV, G), (
        "what are the genres of the other movies by the director of {e}",
        "which genres do other films directed by the director of {e} belong to",
        "what genre are the other movies directed by the director of {e}",
        "other films that share a director with {e} are of what genres")),
    QuestionType("movie_to_director_to_movie_to_year", (D, D_INV, Y), (
        "when were the other movies by the director of {e} released",
        "what are the release years of other films directed by the director of {e}",
        "in which years were the other movies directed by the director of {e} released",
        "what years were other films that share a director with {e} released")),
    QuestionType("movie_to_actor_to_movie_to_director", (A, A_INV, D), (
        "who directed the other movies starring the actors of {e}",
        "who are the directors of other films with the actors of {e}",
        "the other movies starring the actors of {e} were directed by whom",
        "which directors directed other films that share actors with {e}")),
    QuestionType("movie_to_actor_to_movie_to_genre", (A, A_INV, G), (
        "what are the genres of the other movies starring the actors of {e}",
        "which genres do other films with the actors of {e} belong to",
        "what genre are the other movies starring the actors of {e}",
        "other films that share actors with {e} are of what genres")),
    QuestionType("movie_to_actor_to_movie_to_year", (A, A_INV, Y), (
        "when were the other movies starring the actors of {e} released",
        "what are the release years of other films with the actors of {e}",
        "in which years were the other movies starring the actors of {e} released",
        "what years were other films that share actors with {e} released")),
)


def mask_template(template: str) -> str:
    """템플릿의 {e}를 <e> 토큰으로 바꾼다. 이 문자열이 '질문 템플릿'의 식별자가 된다."""
    return " ".join(template.replace("{e}", f" {ENT} ").split())


@dataclass
class Question:
    text: str             # 예: "who directed the movies starring [Cary Grant]"
    topic: str            # 토픽 엔티티 이름
    answers: list[str]    # 정답 엔티티 이름들
    template: str         # 토픽을 <e>로 가린 문장
    qtype: str            # 질문 유형 이름 (분석용)
    path: list[str]       # 정답 관계 경로 (분석용)

    @property
    def hops(self) -> int:
        return len(self.path)


def save_questions(questions: list[Question], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for q in questions:
            f.write(json.dumps(asdict(q), ensure_ascii=False) + "\n")


def load_questions(path: Path) -> list[Question]:
    with open(path, encoding="utf-8") as f:
        return [Question(**json.loads(line)) for line in f if line.strip()]


class QuestionEncoder:
    """질문 템플릿을 에이전트가 쓰는 숫자 표현으로 바꾼다.

    template_id   학습용 템플릿마다 고유한 번호. 표 기반 에이전트의 상태로 쓴다.
                  학습에 없던 템플릿은 번호가 없으므로 -1을 돌려준다.
    bow           bag-of-words 벡터(단어 등장 횟수). 신경망 에이전트의 입력으로 쓴다.
                  학습 질문에 없던 단어는 무시한다.
    """

    def __init__(self, train_questions: list[Question]):
        self.templates = sorted({q.template for q in train_questions})
        self.template_index = {t: i for i, t in enumerate(self.templates)}
        self.vocab = sorted({w for t in self.templates for w in t.split()})
        self.word_index = {w: i for i, w in enumerate(self.vocab)}

    def template_id(self, template: str) -> int:
        return self.template_index.get(template, -1)

    def bow(self, template: str) -> np.ndarray:
        vec = np.zeros(len(self.vocab), dtype=np.float32)
        for word in template.split():
            if word in self.word_index:
                vec[self.word_index[word]] += 1.0
        return vec
