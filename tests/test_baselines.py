"""강화학습을 쓰지 않는 기준선 검증: 탐색이 환경과 같은 규칙으로 경로를 채점하는지, 장난감 KG를 푸는지."""
from __future__ import annotations

from collections import defaultdict
from itertools import product

import pytest

from kgpath.baselines import PathClassifier, PathSearchBaseline, run_baseline
from kgpath.evaluate import evaluate


def test_search_scores_every_path_exactly_like_the_environment(toy):
    """질문 하나에서 가능한 모든 경로의 F1이, 환경에서 그 관계들을 차례로 고르고 STOP 했을 때의 보상과 같아야 한다."""
    kg, env = toy
    baseline = PathSearchBaseline(kg, env.encoder)
    for index, question in enumerate(env.questions):
        totals = defaultdict(float)
        gold = {kg.ent2id[a] for a in question.answers}
        baseline._score_paths(kg.ent2id[question.topic], gold, totals)
        checked = 0
        for hops in (1, 2, 3):
            for path in product(range(kg.num_relations), repeat=hops):
                env.reset(options={"index": index})
                reward, done = 0.0, False
                for action in path + (kg.stop,):
                    _, reward, done, _, _ = env.step(action)
                    if done:
                        break
                # 중간에 더 갈 곳이 없어져 끝난 경로는 탐색에서도 0점(기록 없음)이다.
                assert totals.get(path, 0.0) == pytest.approx(reward), (question.text, path)
                checked += 1
        assert checked == baseline.num_candidates == 6 + 36 + 216


def test_search_baseline_recovers_the_gold_paths_without_path_labels(toy):
    kg, env = toy
    baseline = PathSearchBaseline(kg, env.encoder).fit(env.questions)
    for question in env.questions:
        chosen = baseline.paths[env.encoder.template_id(question.template)]
        assert [kg.action_names[a] for a in chosen] == question.path
    summary = evaluate(baseline, env)["summary"]["all"]
    assert summary["exact"] == 1.0 and summary["path_acc"] == 1.0
    assert baseline.kg_moves > 0


def test_unseen_template_falls_back_to_the_most_similar_training_template(toy):
    kg, env = toy
    baseline = PathSearchBaseline(kg, env.encoder).fit(env.questions)
    unseen = len(env.encoder.templates)
    bow = env.encoder.bow("who directed the film <e>")          # 'film'은 학습 어휘에 없어 무시된다
    obs = {"template": unseen, "bow": bow, "step": 0}
    assert [kg.action_names[a] for a in baseline.plan(obs)] == ["directed_by"]
    assert baseline.nearest_template(bow * 0) == 0              # 아는 단어가 없으면 0번 템플릿


def test_planned_path_agent_stops_after_its_path(toy):
    kg, env = toy
    baseline = PathSearchBaseline(kg, env.encoder).fit(env.questions)
    obs, _ = env.reset(options={"index": 0})                     # 1홉 질문: 관계 하나를 내고 STOP
    assert baseline.act(obs) == kg.action_id["directed_by"]
    obs, _, done, _, _ = env.step(baseline.act(obs))
    assert not done and baseline.act(obs) == kg.stop


def test_path_classifier_learns_the_toy_paths(toy):
    kg, env = toy
    classifier = PathClassifier(kg, env.encoder, seed=0).fit(env.questions)
    assert classifier.train_accuracy == 1.0 and len(classifier.classes) == 3
    summary = evaluate(classifier, env)["summary"]["all"]
    assert summary["exact"] == 1.0 and summary["path_acc"] == 1.0


def test_search_baseline_solves_the_seen_templates_of_the_real_dataset(data):
    """보고서의 핵심 비교 수치: 전수 탐색은 학습에 있던 표현의 test 질문을 모두 맞힌다 (결정적이라 시드와 무관)."""
    final = run_baseline("path_search", data)
    assert final["info"]["candidates_per_question"] == 10 + 100 + 1000
    assert final["test"]["summary"]["all"]["exact"] == 1.0
    assert final["test"]["summary"]["all"]["path_acc"] == 1.0
    assert final["test_new"]["summary"]["all"]["exact"] < 1.0    # 처음 보는 표현은 매칭이 틀릴 수 있다
