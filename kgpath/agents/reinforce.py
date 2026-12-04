"""REINFORCE (Monte-Carlo 정책 경사) + 이동 평균 기준선 + 엔트로피 보너스.

정책 pi(a|s)를 작은 MLP로 두고, 에피소드가 끝난 뒤 반환값 G_t로 갱신한다.

    grad J = E[ sum_t grad log pi(a_t|s_t) * (G_t - b) ],   G_t = sum_{k>=t} gamma^(k-t) r_k

b는 최근 에피소드 반환값의 지수 이동 평균(분산을 줄이는 기준선)이고,
엔트로피 보너스 beta * H[pi]는 정책이 너무 일찍 한 행동으로 굳는 것을 막는다.
batch_episodes개의 에피소드를 모아 한 번 갱신한다.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import Agent, encode_state


class ReinforceAgent(Agent):
    name = "reinforce"

    def __init__(self, obs_dim: int, num_actions: int, hidden: int = 64, lr: float = 1e-3, gamma: float = 0.9,
                 entropy_coef: float = 0.1, batch_episodes: int = 16, baseline_decay: float = 0.95, seed: int = 0):
        torch.manual_seed(seed)
        self.num_actions, self.gamma = num_actions, gamma
        self.entropy_coef, self.batch_episodes, self.baseline_decay = entropy_coef, batch_episodes, baseline_decay
        self.policy = nn.Sequential(nn.Linear(obs_dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                    nn.Linear(hidden, num_actions))
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.baseline = 0.0
        self.baseline_ready = False
        self.log_probs: list[torch.Tensor] = []      # 현재 에피소드의 log pi(a_t|s_t)
        self.entropies: list[torch.Tensor] = []
        self.rewards: list[float] = []
        self.batch_loss: list[torch.Tensor] = []     # 아직 갱신에 쓰지 않은 에피소드들의 손실
        self.updates = 0

    def _distribution(self, obs: dict) -> torch.distributions.Categorical:
        logits = self.policy(torch.from_numpy(encode_state(obs, self.num_actions)))
        mask = torch.from_numpy(obs["action_mask"].astype(bool))
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9), validate_args=False)

    def act(self, obs: dict, explore: bool = False) -> int:
        if not explore:                              # 평가: 확률이 가장 높은 행동
            with torch.no_grad():
                return int(self._distribution(obs).probs.argmax())
        dist = self._distribution(obs)
        action = dist.sample()
        self.log_probs.append(dist.log_prob(action))
        self.entropies.append(dist.entropy())
        return int(action)

    def observe(self, obs: dict, action: int, reward: float, next_obs: dict, done: bool) -> None:
        self.rewards.append(reward)

    def end_episode(self, progress: float) -> None:
        # 1) 이번 에피소드의 반환값 G_t 를 뒤에서부터 계산한다.
        returns, G = [], 0.0
        for r in reversed(self.rewards):
            G = r + self.gamma * G
            returns.append(G)
        returns.reverse()

        # 2) 손실을 쌓아 두고, 기준선은 손실 계산에 쓴 뒤에 갱신한다.
        advantages = torch.tensor(returns, dtype=torch.float32) - self.baseline
        policy_loss = -(torch.stack(self.log_probs) * advantages).sum()
        entropy = torch.stack(self.entropies).sum()
        self.batch_loss.append(policy_loss - self.entropy_coef * entropy)
        if self.baseline_ready:
            self.baseline = self.baseline_decay * self.baseline + (1 - self.baseline_decay) * returns[0]
        else:
            self.baseline, self.baseline_ready = returns[0], True
        self.log_probs, self.entropies, self.rewards = [], [], []

        # 3) batch_episodes개가 모이면 평균 손실로 한 번 갱신한다.
        if len(self.batch_loss) >= self.batch_episodes:
            loss = torch.stack(self.batch_loss).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.batch_loss = []
            self.updates += 1

    def save(self, path) -> None:
        torch.save(self.policy.state_dict(), path)

    def load(self, path) -> None:
        self.policy.load_state_dict(torch.load(path, weights_only=True))
