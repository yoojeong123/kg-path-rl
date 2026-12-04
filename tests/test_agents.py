"""알고리즘 검증: 갱신식이 손 계산과 맞는지, 그리고 실제로 학습이 되는지."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from kgpath.agents import DQNAgent, QLearningAgent, ReinforceAgent, make_agent
from kgpath.agents.common import encode_state, linear_epsilon, state_dim
from kgpath.env import KGPathEnv
from kgpath.evaluate import evaluate


def obs_of(template=0, history=(), mask=(1, 1, 1, 0), max_hops=3, num_actions=4, bow=(1.0, 0.0)):
    h = np.full(max_hops, num_actions, dtype=np.int64)
    h[: len(history)] = history
    return {"template": template, "bow": np.array(bow, dtype=np.float32), "history": h, "step": len(history),
            "action_mask": np.array(mask, dtype=np.int8)}


# ---------------------------------------------------------------- 공통 도구
def test_linear_epsilon_schedule():
    assert linear_epsilon(0.0, 1.0, 0.05, 0.5) == pytest.approx(1.0)
    assert linear_epsilon(0.25, 1.0, 0.05, 0.5) == pytest.approx(0.525)
    assert linear_epsilon(0.5, 1.0, 0.05, 0.5) == pytest.approx(0.05)
    assert linear_epsilon(0.9, 1.0, 0.05, 0.5) == pytest.approx(0.05)


def test_encode_state_layout():
    x = encode_state(obs_of(history=(2,), mask=(0, 1, 0, 1)), num_actions=4)
    assert len(x) == state_dim(vocab_size=2, num_actions=4, max_hops=3) == 2 + 3 * 5 + 4 + 4
    assert x[:2].tolist() == [1.0, 0.0]                                   # bag-of-words
    assert x[2:17].reshape(3, 5).argmax(axis=1).tolist() == [2, 4, 4]     # 이력: 관계 2, 빈 칸, 빈 칸
    assert x[17:21].tolist() == [0.0, 1.0, 0.0, 0.0]                      # 단계 1
    assert x[21:].tolist() == [0.0, 1.0, 0.0, 1.0]                        # 행동 마스크


def test_encode_state_can_use_a_template_one_hot_instead_of_bag_of_words():
    x = encode_state(obs_of(template=2, history=(2,), mask=(0, 1, 0, 1)), num_actions=4, num_templates=5)
    assert len(x) == state_dim(vocab_size=5 + 1, num_actions=4, max_hops=3)
    assert x[:6].tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]               # 템플릿 2번
    assert x[6:].tolist() == encode_state(obs_of(history=(2,), mask=(0, 1, 0, 1)), num_actions=4)[2:].tolist()
    unseen = encode_state(obs_of(template=5), num_actions=4, num_templates=5)
    assert unseen[:6].tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]          # 학습에 없던 템플릿은 마지막 칸


def test_make_agent_question_option(toy):
    kg, env = toy
    templates = len(env.encoder.templates)
    agent = make_agent("dqn", env, seed=0, question="template")
    assert agent.num_templates == templates
    assert agent.q_net[0].in_features == state_dim(templates + 1, env.num_actions, env.max_hops)
    obs, _ = env.reset(seed=0)
    assert env.action_mask()[agent.act(obs)] == 1
    assert make_agent("dqn", env, seed=0).num_templates == 0              # 기본은 bag-of-words
    with pytest.raises(ValueError):
        make_agent("reinforce", env, question="template")


# ---------------------------------------------------------------- Q-learning
def test_q_learning_update_matches_hand_calculation():
    agent = QLearningAgent(num_actions=4, alpha=0.5, gamma=0.9, q_init=0.0)
    s, s2 = obs_of(), obs_of(history=(1,), mask=(1, 0, 0, 1))
    agent.Q[agent.state_key(s2)][:] = [0.2, 9.0, 9.0, 0.6]                # 9.0은 마스크에 막혀 무시되어야 한다
    agent.observe(s, 1, 0.0, s2, done=False)
    assert agent.Q[agent.state_key(s)][1] == pytest.approx(0.5 * (0.0 + 0.9 * 0.6))    # 0.27
    agent.observe(s, 1, 1.0, s2, done=True)                                # 종료 전이: 부트스트랩 없음
    assert agent.Q[agent.state_key(s)][1] == pytest.approx(0.27 + 0.5 * (1.0 - 0.27))


def test_q_learning_state_key_and_greedy_action_respect_mask():
    agent = QLearningAgent(num_actions=4, q_init=0.0)
    s = obs_of(template=7, history=(2, 0), mask=(1, 0, 1, 0))
    assert agent.state_key(s) == (7, 2, 0)
    agent.Q[agent.state_key(s)][:] = [0.1, 5.0, 0.3, 5.0]
    assert agent.act(s) == 2


def test_q_learning_save_and_load(tmp_path):
    agent = QLearningAgent(num_actions=4)
    agent.Q[(3, 1)][:] = [0.1, 0.2, 0.3, 0.4]
    agent.save(tmp_path / "q.json")
    other = QLearningAgent(num_actions=4)
    other.load(tmp_path / "q.json")
    assert other.Q[(3, 1)].tolist() == [0.1, 0.2, 0.3, 0.4]


# ---------------------------------------------------------------- DQN
def test_dqn_target_uses_masked_max_and_ignores_terminal_next_state():
    agent = DQNAgent(obs_dim=4, num_actions=3, gamma=0.5, batch_size=2, learning_starts=10**9)
    for net in (agent.q_net, agent.target_net):                # Q(s, a) = 입력의 앞 세 성분이 그대로 나오게 만든다
        for p in net.parameters():
            torch.nn.init.zeros_(p)
    with torch.no_grad():
        agent.target_net[-1].bias.copy_(torch.tensor([1.0, 5.0, 2.0]))     # Q_target(s', .) = [1, 5, 2]
    x = np.zeros(4, dtype=np.float32)
    agent.buffer.add(x, 0, 0.3, x, np.array([True, False, True]), done=False)   # 행동 1은 마스크로 막힘 -> max = 2
    agent.buffer.add(x, 0, 0.7, x, np.array([True, True, True]), done=True)
    state, action, reward, next_state, next_mask, done = (torch.from_numpy(a) for a in (
        agent.buffer.state[:2], agent.buffer.action[:2], agent.buffer.reward[:2], agent.buffer.next_state[:2],
        agent.buffer.next_mask[:2], agent.buffer.done[:2]))
    with torch.no_grad():
        next_q = agent.target_net(next_state).masked_fill(~next_mask, -1e9).max(dim=1).values
        target = reward + agent.gamma * (1.0 - done) * next_q
    assert target.tolist() == pytest.approx([0.3 + 0.5 * 2.0, 0.7])


def test_dqn_update_reduces_td_error():
    agent = DQNAgent(obs_dim=4, num_actions=3, lr=1e-2, batch_size=8, learning_starts=10**9, seed=0)
    x = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    for _ in range(8):
        agent.buffer.add(x, 1, 1.0, x, np.ones(3, dtype=bool), done=True)
    losses = [agent.update() for _ in range(200)]
    assert losses[-1] < 0.01 < losses[0]
    assert agent.q_net(torch.from_numpy(x))[1].item() == pytest.approx(1.0, abs=0.05)


# ---------------------------------------------------------------- REINFORCE
def test_reinforce_discounted_returns_and_baseline():
    agent = ReinforceAgent(obs_dim=state_dim(2, 4, 3), num_actions=4, gamma=0.5, batch_episodes=100)
    o = obs_of()
    for reward in (0.0, 0.0, 1.0):                              # 3단계 에피소드, 마지막에만 보상
        agent.act(o, explore=True)
        agent.observe(o, 0, reward, o, False)
    agent.end_episode(0.0)
    assert agent.baseline == pytest.approx(0.25), "첫 에피소드의 G_0 = 0.5^2 * 1"
    assert len(agent.batch_loss) == 1 and agent.updates == 0 and agent.rewards == []


def test_reinforce_never_samples_masked_actions():
    agent = ReinforceAgent(obs_dim=state_dim(2, 4, 3), num_actions=4, seed=0)
    o = obs_of(mask=(0, 1, 0, 1))
    assert {agent.act(o, explore=True) for _ in range(200)} <= {1, 3}


# ---------------------------------------------------------------- 실제로 배우는지 (장난감 KG)
# REINFORCE만 exact 보상으로 확인한다. 기본 보상(F1)에서는 3홉 질문에 부분 점수(F1 0.67)를 주는 틀린 경로에 정책이
# 먼저 굳는 시드가 있다. lr=0.005로 시드 24개를 돌렸을 때 4개가 3,000 에피소드 뒤에도 네 질문을 다 맞히지 못했고,
# 1개는 10,000 에피소드 뒤에도 그랬다. 부분 점수가 없는 exact 보상에서는 시드 20개가 모두 6,000 에피소드 뒤에
# 네 질문을 다 맞혔다. 짧은 예산에 맞춰 lr도 키웠다.
@pytest.mark.parametrize("algo, episodes, reward_type, hparams", [
    ("q_learning", 600, "f1", {}), ("dqn", 1500, "f1", {}), ("reinforce", 6000, "exact", {"lr": 0.005})])
def test_agents_solve_the_toy_problem(toy, algo, episodes, reward_type, hparams):
    kg, env = toy
    env = KGPathEnv(kg, env.questions, env.encoder, reward=reward_type)
    agent = make_agent(algo, env, seed=0, **hparams)
    env.reset(seed=0)
    for episode in range(1, episodes + 1):
        obs, _ = env.reset()
        done = False
        while not done:
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _, _ = env.step(action)
            agent.observe(obs, action, reward, next_obs, done)
            obs = next_obs
        agent.end_episode(episode / episodes)
    summary = evaluate(agent, env)["summary"]["all"]
    assert summary["exact"] == 1.0 and summary["path_acc"] == 1.0
