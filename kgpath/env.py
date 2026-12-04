"""'질문에 맞는 관계 경로 탐색'을 MDP로 정의한 Gymnasium 환경.

에피소드 하나 = 질문 하나. 에이전트는 토픽 엔티티에서 출발해 따라갈 관계를 한 홉씩 고른다.

  상태   s_t = (질문, 지금까지 고른 관계 이력, 현재 위치)
               '현재 위치'는 고른 관계들을 따라가 도달한 엔티티 집합(frontier)이다.
  행동   a_t = 방향 관계 2R개 중 하나(한 홉 이동) 또는 STOP(현재 frontier를 답으로 제출)
  전이   결정적. frontier의 모든 엔티티를 고른 관계로 한 홉 이동시키고, 토픽 엔티티는 결과에서 뺀다.
         (예: "X와 감독이 같은 다른 영화"에서 X 자신이 답에 섞이지 않게 한다.)
  종료   STOP을 고르거나, max_hops번 이동했거나, frontier가 비면(더 갈 곳이 없으면) 끝난다.
  보상   종료 시점에만 준다. 최종 frontier(예측 답 집합)를 정답 집합과 비교한다.
           f1     집합 F1 (기본값, 부분 점수 있음)
           exact  두 집합이 완전히 같을 때만 1
           hit    하나라도 겹치면 1 (느슨한 보상)
         step_penalty > 0 이면 이동할 때마다 그만큼 감점한다.

관측(Dict)
  template     학습용 질문 템플릿 번호 (처음 보는 템플릿은 num_templates). 표 기반 에이전트용
  bow          질문의 bag-of-words 벡터. 신경망 에이전트용
  history      지금까지 고른 관계, 빈 칸은 num_actions
  step         지금까지 내린 결정 수
  action_mask  지금 고를 수 있는 행동 (간선이 있는 관계, 그리고 한 홉 이상 이동한 뒤의 STOP)

정답 집합, 정답 경로, 질문 유형은 관측에 들어가지 않는다.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .kg import KnowledgeGraph
from .questions import Question, QuestionEncoder

REWARD_TYPES = ("f1", "exact", "hit")


def set_scores(pred: set[int], gold: set[int]) -> dict[str, float]:
    """예측 집합과 정답 집합의 F1, 완전 일치(exact), 겹침 여부(hit)."""
    inter = len(pred & gold)
    f1 = 2.0 * inter / (len(pred) + len(gold)) if inter else 0.0
    return {"f1": f1, "exact": float(pred == gold), "hit": float(inter > 0)}


class KGPathEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, kg: KnowledgeGraph, questions: list[Question], encoder: QuestionEncoder,
                 reward: str = "f1", max_hops: int = 3, step_penalty: float = 0.0):
        if reward not in REWARD_TYPES:
            raise ValueError(f"reward는 {REWARD_TYPES} 중 하나여야 합니다: {reward}")
        self.kg, self.questions, self.encoder = kg, questions, encoder
        self.reward_type, self.max_hops, self.step_penalty = reward, max_hops, step_penalty
        self.num_actions = kg.num_actions
        self.action_space = spaces.Discrete(kg.num_actions)
        self.observation_space = spaces.Dict({
            "template": spaces.Discrete(len(encoder.templates) + 1),
            "bow": spaces.Box(0.0, 20.0, shape=(len(encoder.vocab),), dtype=np.float32),
            "history": spaces.Box(0, kg.num_actions, shape=(max_hops,), dtype=np.int64),
            "step": spaces.Discrete(max_hops + 1),
            "action_mask": spaces.MultiBinary(kg.num_actions),
        })
        # 질문별로 변하지 않는 값은 미리 계산해 둔다.
        unseen = len(encoder.templates)                    # 학습에 없던 템플릿에 주는 번호
        self._template = [encoder.template_id(q.template) if encoder.template_id(q.template) >= 0 else unseen
                          for q in questions]
        self._bow = [encoder.bow(q.template) for q in questions]
        self._topic = [kg.ent2id[q.topic] for q in questions]
        self._gold = [{kg.ent2id[a] for a in q.answers} for q in questions]
        self.index = 0

    # ------------------------------------------------------------------ Gymnasium API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """options={"index": i} 로 i번째 질문을 고른다. 없으면 무작위 질문."""
        super().reset(seed=seed)
        if options and "index" in options:
            self.index = int(options["index"])
        else:
            self.index = int(self.np_random.integers(len(self.questions)))
        self.topic = self._topic[self.index]
        self.frontier: set[int] = {self.topic}
        self.path: list[int] = []
        self.steps = 0
        self.done = False
        return self._obs(), {"index": self.index}

    def step(self, action: int):
        if self.done:
            raise RuntimeError("에피소드가 끝났습니다. reset()을 먼저 호출하세요.")
        action = int(action)
        reward = 0.0
        if action == self.kg.stop:
            self.done = True
        else:
            self.frontier = self.kg.move(self.frontier, action) - {self.topic}
            self.path.append(action)
            reward -= self.step_penalty
            if not self.frontier or len(self.path) >= self.max_hops:
                self.done = True
        self.steps += 1

        info = {"index": self.index}
        if self.done:
            scores = set_scores(self.frontier, self._gold[self.index])
            reward += scores[self.reward_type]
            question = self.questions[self.index]
            info.update(scores, path=[self.kg.action_names[a] for a in self.path],
                        path_correct=[self.kg.action_names[a] for a in self.path] == question.path,
                        prediction=sorted(self.kg.entities[e] for e in self.frontier))
        return self._obs(), reward, self.done, False, info

    def action_mask(self) -> np.ndarray:
        mask = np.zeros(self.num_actions, dtype=np.int8)
        if not self.done:
            mask[: self.kg.num_relations] = self.kg.valid_relations(self.frontier)
            mask[self.kg.stop] = len(self.path) >= 1          # 최소 한 홉은 이동해야 답을 낼 수 있다
        return mask

    def render(self) -> str:
        path = " -> ".join(self.kg.action_names[a] for a in self.path) or "(출발)"
        here = ", ".join(sorted(self.kg.entities[e] for e in self.frontier)[:5])
        return f"{self.questions[self.index].text} | 경로: {path} | 현재 위치({len(self.frontier)}): {here}"

    # ------------------------------------------------------------------ 내부
    def _obs(self) -> dict:
        history = np.full(self.max_hops, self.num_actions, dtype=np.int64)
        history[: len(self.path)] = self.path
        return {"template": self._template[self.index], "bow": self._bow[self.index].copy(), "history": history,
                "step": self.steps, "action_mask": self.action_mask()}
