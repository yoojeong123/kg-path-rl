"""환경(MDP) 규칙 검증: 전이, 행동 마스크, 종료 조건, 보상."""
from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from kgpath.env import KGPathEnv, set_scores


def names(env: KGPathEnv) -> set[str]:
    return {env.kg.entities[e] for e in env.frontier}


def valid_actions(env: KGPathEnv, obs: dict) -> set[str]:
    return {env.kg.action_names[a] for a in np.flatnonzero(obs["action_mask"])}


def act(env: KGPathEnv, name: str):
    return env.step(env.kg.action_id[name])


def test_one_hop_then_stop(toy):
    kg, env = toy
    obs, _ = env.reset(options={"index": 0})                 # "who directed [M1]"
    assert valid_actions(env, obs) == {"directed_by", "release_year", "starred_actors"}, \
        "영화에서는 정방향 관계만 유효하고, 첫 단계에서는 STOP을 고를 수 없다"
    obs, reward, done, _, _ = act(env, "directed_by")
    assert names(env) == {"D1"} and reward == 0.0 and not done, "중간 단계의 보상은 0"
    assert valid_actions(env, obs) == {"directed_by^-1", "STOP"}
    obs, reward, done, _, info = act(env, "STOP")
    assert done and reward == 1.0 and info["exact"] == 1.0 and info["path_correct"]
    assert info["path"] == ["directed_by"] and info["prediction"] == ["D1"]


def test_topic_entity_is_excluded(toy):
    kg, env = toy
    env.reset(options={"index": 1})                           # "[M1]과 감독이 같은 다른 영화"
    act(env, "directed_by")
    act(env, "directed_by^-1")
    assert names(env) == {"M2"}, "토픽 영화 M1은 결과에서 빠진다"
    _, reward, done, _, info = act(env, "STOP")
    assert done and reward == 1.0 and info["path_correct"]


def test_three_hops_end_without_stop(toy):
    kg, env = toy
    env.reset(options={"index": 2})
    act(env, "starred_actors")
    assert names(env) == {"A1", "A2"}
    act(env, "starred_actors^-1")
    assert names(env) == {"M2", "M3"}
    obs, reward, done, _, info = act(env, "release_year")
    assert names(env) == {"1999", "2005"}
    assert done and reward == 1.0, "max_hops번 이동하면 STOP 없이 끝난다"
    assert not obs["action_mask"].any(), "끝난 뒤에는 고를 수 있는 행동이 없다"


def test_dead_end_gives_zero_reward(toy):
    kg, env = toy
    env.reset(options={"index": 3})                           # 토픽 M3, 감독 D2의 영화는 M3뿐
    act(env, "directed_by")
    _, reward, done, _, info = act(env, "directed_by^-1")     # {M3}에서 토픽을 빼면 공집합
    assert done and reward == 0.0 and info["prediction"] == []


def test_wrong_path_gets_partial_credit(toy):
    kg, env = toy
    env.reset(options={"index": 1})                           # 정답 {M2}
    act(env, "starred_actors")
    act(env, "starred_actors^-1")                             # 예측 {M2, M3}
    _, reward, done, _, info = act(env, "STOP")
    assert reward == pytest.approx(2 / 3) and info["exact"] == 0.0 and info["hit"] == 1.0
    assert not info["path_correct"]


@pytest.mark.parametrize("reward_type, expected", [("f1", 2 / 3), ("exact", 0.0), ("hit", 1.0)])
def test_reward_types(toy, reward_type, expected):
    kg, env = toy
    env = KGPathEnv(kg, env.questions, env.encoder, reward=reward_type)
    env.reset(options={"index": 1})
    act(env, "starred_actors")
    act(env, "starred_actors^-1")
    _, reward, _, _, _ = act(env, "STOP")
    assert reward == pytest.approx(expected)


def test_step_penalty(toy):
    kg, env = toy
    env = KGPathEnv(kg, env.questions, env.encoder, step_penalty=0.1)
    env.reset(options={"index": 0})
    _, r1, _, _, _ = act(env, "directed_by")
    _, r2, _, _, _ = act(env, "STOP")
    assert r1 == pytest.approx(-0.1) and r2 == pytest.approx(1.0), "이동에만 감점이 붙고 STOP에는 붙지 않는다"


def test_observation_contents(toy):
    kg, env = toy
    obs, _ = env.reset(options={"index": 0})
    assert obs["step"] == 0 and obs["history"].tolist() == [kg.num_actions] * 3
    assert obs["bow"].sum() == 3 and obs["template"] == env.encoder.template_id("who directed <e>")
    obs, *_ = act(env, "directed_by")
    assert obs["step"] == 1 and obs["history"].tolist() == [kg.action_id["directed_by"], kg.num_actions, kg.num_actions]


def test_set_scores():
    assert set_scores({1, 2}, {1, 2}) == {"f1": 1.0, "exact": 1.0, "hit": 1.0}
    assert set_scores(set(), {1}) == {"f1": 0.0, "exact": 0.0, "hit": 0.0}
    assert set_scores({1, 2, 3, 4}, {1, 2})["f1"] == pytest.approx(2 / 3)


def test_gymnasium_api(toy):
    check_env(toy[1], skip_render_check=True)


def test_step_after_done_raises(toy):
    kg, env = toy
    env.reset(options={"index": 0})
    act(env, "directed_by")
    act(env, "STOP")
    with pytest.raises(RuntimeError):
        act(env, "STOP")
