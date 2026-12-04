"""에이전트 하나를 학습한다.

사용 예
    python scripts/train.py --algo q_learning --seed 0 --out results/demo/q_learning
    python scripts/train.py --algo dqn --episodes 10000 --set lr=0.0003 target_update=500
    python scripts/train.py --algo reinforce --reward exact --set entropy_coef=0.05

--set 으로 알고리즘별 하이퍼파라미터(각 에이전트 생성자의 인자)를 바꿀 수 있다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.agents import ALGOS  # noqa: E402
from kgpath.env import REWARD_TYPES  # noqa: E402
from kgpath.train import train  # noqa: E402


def parse_value(text: str):
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algo", choices=ALGOS, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20_000)
    ap.add_argument("--reward", choices=REWARD_TYPES, default="f1")
    ap.add_argument("--step-penalty", type=float, default=0.0)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--out", type=Path, default=None, help="결과 저장 디렉터리 (생략하면 저장하지 않는다)")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="하이퍼파라미터 덮어쓰기")
    args = ap.parse_args()
    hparams = {k: parse_value(v) for k, v in (item.split("=", 1) for item in args.set)}
    train(args.algo, seed=args.seed, episodes=args.episodes, reward=args.reward, step_penalty=args.step_penalty,
          eval_every=args.eval_every, out_dir=args.out, **hparams)


if __name__ == "__main__":
    main()
