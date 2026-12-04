"""알고리즘 이름으로 에이전트를 만든다. 기본 하이퍼파라미터는 각 클래스의 생성자 기본값이다."""
from __future__ import annotations

from ..env import KGPathEnv
from .common import Agent, RandomAgent, state_dim
from .dqn import DQNAgent
from .q_learning import QLearningAgent
from .reinforce import ReinforceAgent

ALGOS = ("q_learning", "dqn", "reinforce")

__all__ = ["ALGOS", "Agent", "DQNAgent", "QLearningAgent", "RandomAgent", "ReinforceAgent", "make_agent"]


def make_agent(algo: str, env: KGPathEnv, seed: int = 0, **hparams) -> Agent:
    """hparams 로 생성자 기본값을 덮어쓴다 (예: alpha=0.5, lr=3e-4)."""
    if algo == "random":
        return RandomAgent(seed)
    if algo == "q_learning":
        return QLearningAgent(env.num_actions, seed=seed, **hparams)
    obs_dim = state_dim(len(env.encoder.vocab), env.num_actions, env.max_hops)
    if algo == "dqn":
        return DQNAgent(obs_dim, env.num_actions, seed=seed, **hparams)
    if algo == "reinforce":
        return ReinforceAgent(obs_dim, env.num_actions, seed=seed, **hparams)
    raise ValueError(f"알 수 없는 알고리즘: {algo} (가능한 값: {ALGOS + ('random',)})")
