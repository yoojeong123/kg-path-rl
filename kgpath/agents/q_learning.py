"""표 기반 Q-learning.

상태를 (질문 템플릿 번호, 지금까지 고른 관계 이력)으로 두고 Q 테이블을 직접 갱신한다.

    Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_a' Q(s', a') - Q(s, a) ]

탐색은 epsilon-greedy이고, 탐색 행동과 max 모두 고를 수 있는 행동(action_mask) 안에서만 고른다.
템플릿마다 따로 값을 배우므로 학습 때 보지 못한 표현의 질문에는 대응하지 못한다.
"""
from __future__ import annotations

import json
from collections import defaultdict

import numpy as np

from .common import Agent, linear_epsilon


class QLearningAgent(Agent):
    name = "q_learning"

    def __init__(self, num_actions: int, alpha: float = 0.2, gamma: float = 0.9, eps_start: float = 1.0,
                 eps_end: float = 0.05, eps_decay: float = 0.5, q_init: float = 1.0, seed: int = 0):
        self.num_actions = num_actions
        self.alpha, self.gamma = alpha, gamma
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)
        # 보상이 0~1이므로 q_init=1 은 아직 해 보지 않은 행동을 좋게 보는 낙관적 초기화(optimistic initial values)다.
        # 덕분에 epsilon이 줄어든 뒤에도 안 가 본 경로를 체계적으로 시도한다. q_init=0 이면 일반적인 0 초기화.
        self.Q: dict[tuple, np.ndarray] = defaultdict(lambda: np.full(num_actions, float(q_init)))

    @staticmethod
    def state_key(obs: dict) -> tuple:
        return (int(obs["template"]), *(int(a) for a in obs["history"][: obs["step"]]))

    def act(self, obs: dict, explore: bool = False) -> int:
        valid = np.flatnonzero(obs["action_mask"])
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        q = self.Q[self.state_key(obs)][valid]
        if not explore:                            # 평가: 난수를 쓰지 않는다 (동률이면 번호가 앞선 행동)
            return int(valid[q.argmax()])
        best = valid[q == q.max()]
        return int(self.rng.choice(best))          # 학습: 값이 같은 행동이 여럿이면 무작위로 고른다

    def observe(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        target = reward
        if not done:
            valid = np.flatnonzero(next_obs["action_mask"])
            target += self.gamma * self.Q[self.state_key(next_obs)][valid].max()
        q = self.Q[self.state_key(obs)]
        q[action] += self.alpha * (target - q[action])

    def end_episode(self, progress: float) -> None:
        self.epsilon = linear_epsilon(progress, self.eps_start, self.eps_end, self.eps_decay)

    def save(self, path) -> None:
        table = {",".join(map(str, key)): values.tolist() for key, values in self.Q.items()}
        with open(path, "w") as f:
            json.dump(table, f)

    def load(self, path) -> None:
        with open(path) as f:
            for key, values in json.load(f).items():
                self.Q[tuple(int(k) for k in key.split(","))] = np.array(values)
