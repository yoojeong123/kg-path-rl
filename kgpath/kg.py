"""소규모 지식그래프(KG).

트리플 (head, relation, tail)을 읽어 '엔티티 집합을 관계 하나만큼 이동'시키는 연산을 제공한다.
관계는 양방향으로 따라갈 수 있어야 하므로 방향 관계(directed relation)로 번호를 매긴다.

    0 .. R-1     정방향   head --r-->    tail   (예: directed_by      영화 -> 감독)
    R .. 2R-1    역방향   tail --r^-1--> head   (예: directed_by^-1   감독 -> 영화)

에이전트의 행동은 방향 관계 2R개와 STOP(= 2R) 하나다.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

Triple = tuple[str, str, str]


class KnowledgeGraph:
    def __init__(self, triples: list[Triple]):
        self.triples = list(triples)
        self.entities = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
        self.relations = sorted({r for _, r, _ in triples})          # 기본(정방향) 관계 이름
        self.ent2id = {e: i for i, e in enumerate(self.entities)}
        R = len(self.relations)
        self.num_relations = 2 * R                                    # 방향 관계 수
        self.stop = 2 * R                                             # STOP 행동 번호
        self.num_actions = 2 * R + 1
        self.action_names = self.relations + [f"{r}^-1" for r in self.relations] + ["STOP"]
        self.action_id = {name: i for i, name in enumerate(self.action_names)}

        # adj[d][e] = 엔티티 e에서 방향 관계 d로 한 홉 갔을 때 도달하는 엔티티 목록
        self.adj: list[dict[int, list[int]]] = [defaultdict(list) for _ in range(2 * R)]
        for h, r, t in triples:
            hid, rid, tid = self.ent2id[h], self.relations.index(r), self.ent2id[t]
            self.adj[rid][hid].append(tid)
            self.adj[rid + R][tid].append(hid)

    @classmethod
    def load(cls, path: Path) -> "KnowledgeGraph":
        """탭으로 구분된 트리플 파일(head \\t relation \\t tail)을 읽는다."""
        with open(path, encoding="utf-8") as f:
            return cls([tuple(line.rstrip("\n").split("\t")) for line in f if line.strip()])

    def move(self, frontier: set[int], relation: int) -> set[int]:
        """frontier의 모든 엔티티에서 관계 relation을 따라 한 홉 이동한 결과 집합."""
        out: set[int] = set()
        for entity in frontier:
            out.update(self.adj[relation].get(entity, ()))
        return out

    def valid_relations(self, frontier: set[int]) -> np.ndarray:
        """frontier에서 실제로 따라갈 간선이 있는 방향 관계를 bool 배열 (2R,)로 돌려준다."""
        return np.array([any(e in self.adj[d] for e in frontier) for d in range(self.num_relations)], dtype=bool)

    def follow(self, topic: int, path: list[int]) -> set[int]:
        """토픽 엔티티에서 관계 경로를 끝까지 따라간 결과. 환경과 같은 규칙(토픽 제외)을 쓴다."""
        frontier = {topic}
        for relation in path:
            frontier = self.move(frontier, relation) - {topic}
        return frontier
