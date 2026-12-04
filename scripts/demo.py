"""학습된 에이전트로 질문에 답해 본다. 고른 관계 경로와 단계별 위치, 최종 답을 출력한다.

사용 예
    python scripts/demo.py --algo dqn "who directed the movies starring [Cary Grant]"
    python scripts/demo.py --algo q_learning          # 질문을 생략하면 test 질문 5개를 무작위로 풀어 본다
    python scripts/demo.py --algo reinforce --model results/runs/main/reinforce/seed3/model.pt "who wrote [Charade]"

질문에는 토픽 엔티티를 [대괄호]로 표시한다. 엔티티 이름은 data/kg_triples.tsv 에 있는 것과 같아야 한다.
"""
from __future__ import annotations

import argparse
import difflib
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.agents import ALGOS, make_agent  # noqa: E402
from kgpath.dataset import load_dataset  # noqa: E402
from kgpath.env import KGPathEnv  # noqa: E402
from kgpath.questions import ENT, Question  # noqa: E402
from kgpath.train import MODEL_FILE  # noqa: E402


def parse_question(text: str, entities: list[str]) -> Question:
    match = re.search(r"\[(.+?)\]", text)
    if match is None:
        sys.exit("질문에 토픽 엔티티를 [대괄호]로 표시해 주세요. 예: who directed [Charade]")
    topic = match.group(1)
    if topic not in entities:
        close = difflib.get_close_matches(topic, entities, n=5)
        sys.exit(f"KG에 없는 엔티티입니다: {topic}\n비슷한 이름: {', '.join(close) or '없음'}")
    template = " ".join((text[: match.start()] + f" {ENT} " + text[match.end():]).lower().split())
    return Question(text=text, topic=topic, answers=[], template=template, qtype="", path=[])


def solve(agent, env: KGPathEnv, index: int) -> dict:
    obs, _ = env.reset(options={"index": index})
    print(f"\nQ: {env.questions[index].text}")
    done, step = False, 0
    while not done:
        action = agent.act(obs, explore=False)
        obs, _, done, _, info = env.step(action)
        step += 1
        here = ", ".join(sorted(env.kg.entities[e] for e in env.frontier)[:6])
        more = f" 외 {len(env.frontier) - 6}개" if len(env.frontier) > 6 else ""
        print(f"  {step}단계  행동: {env.kg.action_names[action]:<19s} 현재 위치({len(env.frontier)}): {here}{more}")
    print(f"  답: {', '.join(info['prediction']) or '(없음)'}")
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help='예: "who directed the movies starring [Cary Grant]"')
    ap.add_argument("--algo", choices=ALGOS, default="dqn")
    ap.add_argument("--model", type=Path, default=None, help="모델 파일 (기본: checkpoints/<algo>.*)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_dataset()
    model = args.model or ROOT / "checkpoints" / (args.algo + Path(MODEL_FILE[args.algo]).suffix)
    if args.question:
        env = KGPathEnv(data.kg, [parse_question(args.question, data.kg.entities)], data.encoder)
        agent = make_agent(args.algo, env)
        agent.load(model)
        solve(agent, env, 0)
        return

    env = data.make_env("test")
    agent = make_agent(args.algo, env)
    agent.load(model)
    for index in random.Random(args.seed).sample(range(len(env.questions)), 5):
        info = solve(agent, env, index)
        gold = env.questions[index]
        print(f"  정답: {', '.join(gold.answers)}  ->  {'일치' if info['exact'] else '불일치'}"
              f"  (정답 경로: {' > '.join(gold.path)})")


if __name__ == "__main__":
    main()
