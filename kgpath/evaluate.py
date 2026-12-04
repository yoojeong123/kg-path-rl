"""평가: 질문마다 탐색 없이(greedy) 에피소드를 한 번 실행하고 지표를 요약한다.

지표
  exact     예측 답 집합이 정답 집합과 완전히 같은 질문의 비율 (정답률)
  f1        예측 답 집합과 정답 집합의 F1 평균
  path_acc  고른 관계 경로가 질문의 정답 경로와 같은 비율
  path_len  이동한 홉 수의 평균
"""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np

from .agents.common import Agent
from .env import KGPathEnv

METRICS = ("exact", "f1", "path_acc", "path_len")


def run_episode(agent: Agent, env: KGPathEnv, index: int) -> dict:
    """index번째 질문을 greedy 정책으로 풀고 결과(info)를 돌려준다."""
    obs, _ = env.reset(options={"index": index})
    done = False
    while not done:
        obs, _, done, _, info = env.step(agent.act(obs, explore=False))
    return info


def evaluate(agent: Agent, env: KGPathEnv) -> dict:
    """env의 모든 질문을 한 번씩 풀어 전체·홉별·유형별 지표를 계산한다."""
    rows = []
    for i, question in enumerate(env.questions):
        info = run_episode(agent, env, i)
        rows.append({"hops": question.hops, "qtype": question.qtype, "exact": info["exact"], "f1": info["f1"],
                     "path_acc": float(info["path_correct"]), "path_len": float(len(info["path"])),
                     "path": " > ".join(info["path"])})

    def mean(selected: list[dict]) -> dict:
        return {m: float(np.mean([r[m] for r in selected])) for m in METRICS} | {"n": len(selected)}

    summary = {"all": mean(rows)}
    for h in sorted({r["hops"] for r in rows}):
        summary[f"hop{h}"] = mean([r for r in rows if r["hops"] == h])

    by_type = defaultdict(list)
    for r in rows:
        by_type[r["qtype"]].append(r)
    types = {}
    for name, members in by_type.items():
        path, count = Counter(r["path"] for r in members).most_common(1)[0]
        types[name] = mean(members) | {"top_path": path, "top_path_share": count / len(members)}
    return {"summary": summary, "by_type": types}
