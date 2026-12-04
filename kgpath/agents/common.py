"""에이전트 공통 부분: 인터페이스, 신경망 입력 벡터, epsilon 스케줄."""
from __future__ import annotations

import numpy as np


class Agent:
    """학습 루프(kgpath/train.py)가 호출하는 인터페이스.

    한 에피소드는 다음 순서로 진행된다.
        action = agent.act(obs, explore=True)
        agent.observe(obs, action, reward, next_obs, done)     # 매 단계
        agent.end_episode(progress)                            # 에피소드가 끝날 때 (progress: 학습 진행률 0~1)
    """

    name = "agent"

    def act(self, obs: dict, explore: bool = False) -> int:
        raise NotImplementedError

    def observe(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        pass

    def end_episode(self, progress: float) -> None:
        pass

    def save(self, path) -> None:
        raise NotImplementedError

    def load(self, path) -> None:
        raise NotImplementedError


class RandomAgent(Agent):
    """고를 수 있는 행동 중에서 균등하게 고르는 기준선."""

    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def act(self, obs: dict, explore: bool = False) -> int:
        return int(self.rng.choice(np.flatnonzero(obs["action_mask"])))


def linear_epsilon(progress: float, start: float, end: float, decay: float) -> float:
    """학습 진행률 progress(0~1)가 decay에 이를 때까지 start에서 end로 선형 감소, 이후 end 유지."""
    frac = min(1.0, progress / decay) if decay > 0 else 1.0
    return start + frac * (end - start)


def state_dim(vocab_size: int, num_actions: int, max_hops: int) -> int:
    return vocab_size + max_hops * (num_actions + 1) + (max_hops + 1) + num_actions


def encode_state(obs: dict, num_actions: int, num_templates: int = 0) -> np.ndarray:
    """관측을 신경망 입력 벡터로 바꾼다.

    [ 질문 표현 | 관계 이력(자리별 one-hot) | 단계(one-hot) | 행동 마스크 ]

    질문 표현은 기본이 bag-of-words다. num_templates > 0 이면 템플릿 번호의 one-hot(길이 num_templates + 1,
    마지막 칸은 학습에 없던 템플릿)을 대신 쓴다. 입력 표현의 효과와 알고리즘의 효과를 나눠 보기 위한 비교용이다.
    """
    history = obs["history"]
    hist = np.zeros((len(history), num_actions + 1), dtype=np.float32)
    hist[np.arange(len(history)), history] = 1.0
    step = np.zeros(len(history) + 1, dtype=np.float32)
    step[obs["step"]] = 1.0
    if num_templates:
        question = np.zeros(num_templates + 1, dtype=np.float32)
        question[obs["template"]] = 1.0
    else:
        question = obs["bow"]
    return np.concatenate([question, hist.ravel(), step, obs["action_mask"].astype(np.float32)])
