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
    """hparams 로 생성자 기본값을 덮어쓴다 (예: alpha=0.5, lr=3e-4).

    question="template" 을 주면 DQN이 질문을 bag-of-words 대신 템플릿 번호 one-hot으로 본다.
    표 기반 Q-learning과 같은 질문 표현을 쓰게 해서, 입력 표현의 효과와 알고리즘의 효과를 나눠 보기 위한 조건이다.
    """
    question = hparams.pop("question", "bow")
    if question not in ("bow", "template") or (question == "template" and algo != "dqn"):
        raise ValueError(f"question={question!r} 은 지원하지 않습니다 ('template'은 dqn에서만 쓸 수 있습니다).")
    if algo == "random":
        return RandomAgent(seed)
    if algo == "q_learning":
        return QLearningAgent(env.num_actions, seed=seed, **hparams)
    obs_dim = state_dim(len(env.encoder.vocab), env.num_actions, env.max_hops)
    if algo == "dqn":
        if question == "template":
            num_templates = len(env.encoder.templates)
            obs_dim = state_dim(num_templates + 1, env.num_actions, env.max_hops)
            return DQNAgent(obs_dim, env.num_actions, seed=seed, num_templates=num_templates, **hparams)
        return DQNAgent(obs_dim, env.num_actions, seed=seed, **hparams)
    if algo == "reinforce":
        return ReinforceAgent(obs_dim, env.num_actions, seed=seed, **hparams)
    raise ValueError(f"알 수 없는 알고리즘: {algo} (가능한 값: {ALGOS + ('random',)})")
