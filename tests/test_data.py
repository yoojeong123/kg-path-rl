"""데이터 검증: KG와 생성된 질문이 의도한 성질을 만족하는지 확인한다."""
from __future__ import annotations

from collections import defaultdict

from kgpath.agents import RandomAgent
from kgpath.evaluate import run_episode
from kgpath.questions import QUESTION_TYPES, mask_template


def test_kg_size_and_relations(data):
    kg = data.kg
    assert kg.relations == ["directed_by", "has_genre", "release_year", "starred_actors", "written_by"]
    assert kg.num_actions == 11 and kg.action_names[kg.stop] == "STOP"
    assert len(kg.triples) == len(set(kg.triples)), "중복 트리플이 없어야 한다"
    movies = {h for h, _, _ in kg.triples}
    assert len(movies) == 148 and len(kg.entities) == 762 and len(kg.triples) == 1241


def test_every_movie_has_exactly_one_year(data):
    years = defaultdict(set)
    for h, r, t in data.kg.triples:
        if r == "release_year":
            years[h].add(t)
    assert all(len(v) == 1 for v in years.values())


def test_following_the_gold_path_reproduces_the_answers(data):
    """정답 경로를 그대로 따라가면 모든 질문에서 정답 집합이 정확히 나와야 한다 (환경 규칙과 라벨의 일치)."""
    kg = data.kg
    for split, questions in data.questions.items():
        env = data.make_env(split)
        for i, q in enumerate(questions):
            env.reset(options={"index": i})
            done = False
            for relation in q.path:
                _, reward, done, _, info = env.step(kg.action_id[relation])
            if not done:
                _, reward, done, _, info = env.step(kg.stop)
            assert done and reward == 1.0 and info["exact"] == 1.0 and info["path_correct"], (split, q.text)


def test_splits_do_not_share_type_topic_pairs(data):
    pairs = {s: {(q.qtype, q.topic) for q in qs} for s, qs in data.questions.items()}
    assert not pairs["train"] & pairs["valid"] and not pairs["train"] & pairs["test"]
    assert pairs["test"] == pairs["test_new"], "test_new 는 test 와 같은 (유형, 토픽)을 새 표현으로 묻는다"


def test_new_templates_are_unseen_in_training(data):
    train_templates = {q.template for q in data.questions["train"]}
    assert all(q.template not in train_templates for q in data.questions["test_new"])
    assert all(q.template in train_templates for q in data.questions["test"])
    assert all(data.encoder.template_id(q.template) == -1 for q in data.questions["test_new"])


def test_seen_templates_are_distinguishable_by_bag_of_words(data):
    """유형이 다른 학습 템플릿끼리 bag-of-words가 같으면 신경망 에이전트가 구분할 수 없다."""
    owner = {}
    for qtype in QUESTION_TYPES:
        for template in qtype.templates[:-1]:
            bag = tuple(data.encoder.bow(mask_template(template)))
            assert owner.setdefault(bag, qtype.name) == qtype.name, template


def test_every_question_type_appears_in_every_split(data):
    for split, questions in data.questions.items():
        assert {q.qtype for q in questions} == {t.name for t in QUESTION_TYPES}, split


def test_random_policy_is_far_from_solving_the_task(data):
    env = data.make_env("valid")
    agent = RandomAgent(seed=0)
    exact = [run_episode(agent, env, i)["exact"] for i in range(len(env.questions))]
    assert sum(exact) / len(exact) < 0.2
