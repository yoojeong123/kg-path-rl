"""DQN: Q 함수를 작은 MLP로 근사한다. 경험 재현 버퍼와 타깃 네트워크를 쓴다.

    y = r + gamma * (1 - done) * max_a' Q_target(s', a')
    L = Huber(Q(s, a), y)

입력은 질문의 bag-of-words와 관계 이력 등으로 만든 벡터(common.encode_state)라서,
표현이 달라도 단어를 공유하는 질문끼리 값을 공유한다.
num_templates 를 주면 bag-of-words 대신 템플릿 번호 one-hot을 쓴다 (입력 표현 비교 실험용).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .common import Agent, encode_state, linear_epsilon


class ReplayBuffer:
    """전이 (s, a, r, s', s'의 마스크, done)을 담는 고정 크기 원형 버퍼."""

    def __init__(self, capacity: int, obs_dim: int, num_actions: int):
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.state = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.action = np.zeros(capacity, dtype=np.int64)
        self.reward = np.zeros(capacity, dtype=np.float32)
        self.next_state = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_mask = np.zeros((capacity, num_actions), dtype=bool)
        self.done = np.zeros(capacity, dtype=np.float32)

    def add(self, state, action, reward, next_state, next_mask, done) -> None:
        i = self.pos
        self.state[i], self.action[i], self.reward[i] = state, action, reward
        self.next_state[i], self.next_mask[i], self.done[i] = next_state, next_mask, float(done)
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        i = rng.integers(0, self.size, size=batch_size)
        arrays = (self.state[i], self.action[i], self.reward[i], self.next_state[i], self.next_mask[i], self.done[i])
        return tuple(torch.from_numpy(a) for a in arrays)


class DQNAgent(Agent):
    name = "dqn"

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64, lr: float = 1e-3, gamma: float = 0.9,
                 buffer_size: int = 20_000, batch_size: int = 64, learning_starts: int = 500,
                 train_every: int = 2, target_update: int = 250, eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay: float = 0.5, seed: int = 0, num_templates: int = 0):
        torch.manual_seed(seed)
        self.num_actions, self.gamma = num_actions, gamma
        self.num_templates = num_templates      # 0이면 bag-of-words 입력(기본), 아니면 템플릿 one-hot 입력
        self.batch_size, self.learning_starts = batch_size, learning_starts
        self.train_every, self.target_update = train_every, target_update
        self.eps_start, self.eps_end, self.eps_decay = eps_start, eps_end, eps_decay
        self.epsilon = eps_start
        self.rng = np.random.default_rng(seed)

        def make_net() -> nn.Module:
            return nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, num_actions))

        self.q_net, self.target_net = make_net(), make_net()
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_dim, num_actions)
        self.steps = 0          # 환경과 상호작용한 총 단계 수
        self.updates = 0        # 그래디언트 갱신 횟수

    def act(self, obs: dict, explore: bool = False) -> int:
        valid = np.flatnonzero(obs["action_mask"])
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            q = self.q_net(torch.from_numpy(self.encode(obs))).numpy()
        return int(valid[q[valid].argmax()])

    def encode(self, obs: dict) -> np.ndarray:
        return encode_state(obs, self.num_actions, self.num_templates)

    def observe(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        self.buffer.add(self.encode(obs), action, reward, self.encode(next_obs),
                        next_obs["action_mask"].astype(bool), done)
        self.steps += 1
        if self.buffer.size >= self.learning_starts and self.steps % self.train_every == 0:
            self.update()

    def update(self) -> float:
        state, action, reward, next_state, next_mask, done = self.buffer.sample(self.batch_size, self.rng)
        q_sa = self.q_net(state).gather(1, action.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = self.target_net(next_state).masked_fill(~next_mask, -1e9).max(dim=1).values
            target = reward + self.gamma * (1.0 - done) * next_q     # 끝난 전이는 done=1 이라 뒤 항이 0
        loss = F.smooth_l1_loss(q_sa, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        return loss.item()

    def end_episode(self, progress: float) -> None:
        self.epsilon = linear_epsilon(progress, self.eps_start, self.eps_end, self.eps_decay)

    def save(self, path) -> None:
        torch.save(self.q_net.state_dict(), path)

    def load(self, path) -> None:
        self.q_net.load_state_dict(torch.load(path, weights_only=True))
        self.target_net.load_state_dict(self.q_net.state_dict())
