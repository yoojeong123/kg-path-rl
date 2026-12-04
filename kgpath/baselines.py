"""강화학습을 쓰지 않는 기준선. '이 문제에 강화학습이 꼭 필요한가'를 가늠하기 위한 비교 대상이다.

PathSearchBaseline   전수 탐색 + 템플릿 매칭.
    감독 신호는 강화학습과 같다: 학습 질문의 정답 집합만 쓰고 정답 경로는 쓰지 않는다.
    학습  템플릿마다 가능한 관계 경로(1~max_hops홉)를 전부 실행해 보고, 그 템플릿의 학습 질문들에서 F1 합이 가장
          큰 경로를 기억한다. 동률이면 짧은 경로, 그래도 같으면 관계 번호가 앞선 경로를 고른다.
    추론  학습에 있던 템플릿이면 기억한 경로를 실행한다. 처음 보는 템플릿이면 bag-of-words 코사인 유사도가 가장
          높은 학습 템플릿의 경로를 실행한다.

PathClassifier       지도학습 분류기.
    정답 경로 라벨을 쓴다. 강화학습보다 감독이 강하므로 같은 조건의 비교가 아니라 참고용 상한으로만 본다.
    질문의 bag-of-words로 정답 경로의 종류를 맞히는 선형 softmax 분류기다.

두 기준선 모두 Agent 인터페이스를 따르므로, kgpath.evaluate.evaluate 로 강화학습 에이전트와 똑같은 환경에서
똑같은 지표로 평가한다. 질문을 보고 경로 하나를 정한 뒤 그대로 실행한다는 점만 다르다.
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import torch
from torch import nn

from .agents.common import Agent
from .env import set_scores
from .evaluate import evaluate
from .kg import KnowledgeGraph
from .questions import Question, QuestionEncoder

BASELINES = ("path_search", "path_classifier")


class PlannedPathAgent(Agent):
    """첫 단계에서 경로를 정하고(plan), 그 경로의 관계를 차례로 낸 뒤 STOP 하는 에이전트."""

    def __init__(self, kg: KnowledgeGraph, encoder: QuestionEncoder):
        self.kg, self.encoder = kg, encoder
        self._plan: tuple[int, ...] = ()

    def plan(self, obs: dict) -> tuple[int, ...]:
        raise NotImplementedError

    def act(self, obs: dict, explore: bool = False) -> int:
        if obs["step"] == 0:
            self._plan = self.plan(obs)
        step = int(obs["step"])
        return self._plan[step] if step < len(self._plan) else self.kg.stop


class PathSearchBaseline(PlannedPathAgent):
    name = "path_search"

    def __init__(self, kg: KnowledgeGraph, encoder: QuestionEncoder, max_hops: int = 3):
        super().__init__(kg, encoder)
        self.max_hops = max_hops
        self.paths: dict[int, tuple[int, ...]] = {}      # 템플릿 번호 -> 고른 경로
        self.kg_moves = 0                                # 탐색하면서 KG에서 한 홉 이동한 횟수 (탐색 비용)
        bows = np.stack([encoder.bow(t) for t in encoder.templates])
        self._unit_bows = bows / np.linalg.norm(bows, axis=1, keepdims=True)

    @property
    def num_candidates(self) -> int:
        """질문 하나에서 따져 보는 후보 경로 수: R + R^2 + ... + R^max_hops."""
        return sum(self.kg.num_relations ** h for h in range(1, self.max_hops + 1))

    def fit(self, questions: list[Question]) -> "PathSearchBaseline":
        by_template: dict[int, list[tuple[int, set[int]]]] = defaultdict(list)
        for q in questions:
            gold = {self.kg.ent2id[a] for a in q.answers}
            by_template[self.encoder.template_id(q.template)].append((self.kg.ent2id[q.topic], gold))
        for template, members in sorted(by_template.items()):
            totals: dict[tuple[int, ...], float] = defaultdict(float)     # 경로 -> 이 템플릿 질문들의 F1 합
            for topic, gold in members:
                self._score_paths(topic, gold, totals)
            self.paths[template] = min(totals, key=lambda p: (-round(totals[p], 9), len(p), p))
        return self

    def _score_paths(self, topic: int, gold: set[int], totals: dict) -> None:
        """한 질문에서 모든 경로를 실행해 F1을 더한다. 환경과 같은 규칙: 매 홉마다 토픽 제외, 빈 집합이면 종료(0점)."""

        def expand(frontier: set[int], path: tuple[int, ...]) -> None:
            for relation in range(self.kg.num_relations):
                self.kg_moves += 1
                reached = self.kg.move(frontier, relation) - {topic}
                if not reached:                  # 더 갈 곳이 없으면 에피소드가 0점으로 끝난다. 뒤를 이어 볼 필요가 없다.
                    continue
                longer = path + (relation,)
                totals[longer] += set_scores(reached, gold)["f1"]
                if len(longer) < self.max_hops:
                    expand(reached, longer)

        expand({topic}, ())

    def nearest_template(self, bow: np.ndarray) -> int:
        norm = float(np.linalg.norm(bow))
        if norm == 0.0:                          # 아는 단어가 하나도 없으면 0번 템플릿으로 둔다
            return 0
        return int(np.argmax(self._unit_bows @ (bow / norm)))

    def plan(self, obs: dict) -> tuple[int, ...]:
        template = int(obs["template"])
        if template >= len(self.encoder.templates):          # 학습에 없던 템플릿
            template = self.nearest_template(obs["bow"])
        return self.paths[template]

    def info(self) -> dict:
        return {"candidates_per_question": self.num_candidates, "kg_moves": self.kg_moves,
                "templates": len(self.paths)}


class PathClassifier(PlannedPathAgent):
    name = "path_classifier"

    def __init__(self, kg: KnowledgeGraph, encoder: QuestionEncoder, lr: float = 0.1, epochs: int = 300, seed: int = 0):
        super().__init__(kg, encoder)
        self.lr, self.epochs, self.seed = lr, epochs, seed
        self.classes: list[tuple[int, ...]] = []         # 분류 대상: 학습 질문에 나온 정답 경로들
        self.model: nn.Module | None = None
        self.train_accuracy = float("nan")

    def fit(self, questions: list[Question]) -> "PathClassifier":
        torch.manual_seed(self.seed)
        label_of = [tuple(self.kg.action_id[r] for r in q.path) for q in questions]
        self.classes = sorted(set(label_of))
        index = {path: i for i, path in enumerate(self.classes)}
        x = torch.from_numpy(np.stack([self.encoder.bow(q.template) for q in questions]))
        y = torch.tensor([index[path] for path in label_of])
        self.model = nn.Linear(x.shape[1], len(self.classes))
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        for _ in range(self.epochs):                     # 데이터가 작아서 전체를 한 배치로 쓴다
            loss = nn.functional.cross_entropy(self.model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            self.train_accuracy = float((self.model(x).argmax(dim=1) == y).float().mean())
        return self

    def plan(self, obs: dict) -> tuple[int, ...]:
        with torch.no_grad():
            return self.classes[int(self.model(torch.from_numpy(obs["bow"])).argmax())]

    def info(self) -> dict:
        return {"classes": len(self.classes), "train_accuracy": self.train_accuracy, "epochs": self.epochs}


def make_baseline(name: str, kg: KnowledgeGraph, encoder: QuestionEncoder, seed: int = 0) -> PlannedPathAgent:
    if name == "path_search":
        return PathSearchBaseline(kg, encoder)
    if name == "path_classifier":
        return PathClassifier(kg, encoder, seed=seed)
    raise ValueError(f"알 수 없는 기준선: {name} (가능한 값: {BASELINES})")


def run_baseline(name: str, data, seed: int = 0) -> dict:
    """기준선을 train 질문으로 맞추고 valid/test/test_new에서 평가한다. train()이 저장하는 final.json과 같은 모양."""
    torch.set_num_threads(1)                 # 학습 시간을 train()과 같은 조건(스레드 1개)에서 잰다
    start = time.time()
    agent = make_baseline(name, data.kg, data.encoder, seed).fit(data.questions["train"])
    final = {"algo": name, "seed": seed, "fit_time_sec": time.time() - start, "info": agent.info()}
    for split in ("valid", "test", "test_new"):
        final[split] = evaluate(agent, data.make_env(split))
    return final
