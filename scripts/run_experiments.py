"""보고서의 모든 실험을 실행한다. 이미 끝난 실행(final.json 존재)은 건너뛰므로 중간에 끊겨도 이어서 돌릴 수 있다.

결과 위치:  results/runs/<실험 묶음>/<조건 이름>/seed<k>/{curve.json, final.json}  (main 은 model.* 도 저장)

사용 예
    python scripts/run_experiments.py                    # 전체 (2코어 기준 약 20분)
    python scripts/run_experiments.py --groups main      # 알고리즘 비교만
    python scripts/run_experiments.py --workers 4

시드: 기본 하이퍼파라미터를 고르는 예비 실험에는 seed 0만 썼고, 여기서는 seed 1부터 쓴다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

EPISODES = 20_000
MAIN_SEEDS = tuple(range(1, 11))     # 알고리즘 비교: 시드 10개
SEEDS = tuple(range(1, 6))           # 나머지 비교 실험: 시드 5개 (기본 조건은 main의 seed 1~5를 그대로 쓴다)
ALGOS = ("q_learning", "dqn", "reinforce")

# 실험 묶음 -> 조건 이름 -> train() 인자.  기본 조건(각 알고리즘의 기본값)은 "main"에 있다.
EXPERIMENTS: dict[str, dict[str, dict]] = {
    # 1) 알고리즘 비교 (+ 무작위 정책 기준선)
    "main": {algo: {"algo": algo} for algo in ("random",) + ALGOS},
    # 2) 보상 설계: f1(기본) / exact / hit
    "reward": {f"{algo}-{reward}": {"algo": algo, "reward": reward} for algo in ALGOS for reward in ("exact", "hit")},
    # 3) 하이퍼파라미터 민감도 (알고리즘별 핵심 하이퍼파라미터)
    "q_init": {"q_init=0": {"algo": "q_learning", "q_init": 0.0}},
    "q_eps_decay": {f"eps_decay={v}": {"algo": "q_learning", "eps_decay": v} for v in (0.2, 0.8)},
    "q_alpha": {f"alpha={v}": {"algo": "q_learning", "alpha": v} for v in (0.05, 0.5)},
    "dqn_lr": {f"lr={v}": {"algo": "dqn", "lr": v} for v in (0.0003, 0.003)},
    "reinforce_entropy": {f"entropy_coef={v}": {"algo": "reinforce", "entropy_coef": v} for v in (0.0, 0.01, 0.05)},
    # 4) 할인율: gamma=1 이면 같은 답을 주는 긴 경로와 짧은 경로를 구분하지 않는다
    "gamma": {f"{algo}-gamma=1.0": {"algo": algo, "gamma": 1.0} for algo in ("q_learning", "dqn")},
}


def run_one(group: str, name: str, seed: int, kwargs: dict) -> tuple[str, float]:
    from kgpath.agents import RandomAgent
    from kgpath.dataset import load_dataset
    from kgpath.evaluate import evaluate
    from kgpath.train import train

    out_dir = ROOT / "results" / "runs" / group / name / f"seed{seed}"
    start = time.time()
    kwargs = dict(kwargs)
    algo = kwargs.pop("algo")
    if algo == "random":                       # 학습 없이 평가만 한다
        data = load_dataset()
        final = {"algo": "random", "seed": seed}
        for split in ("valid", "test", "test_new"):
            final[split] = evaluate(RandomAgent(seed), data.make_env(split))
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "final.json", "w") as f:
            json.dump(final, f, indent=1)
    else:
        # 모델 파일은 알고리즘 비교(main) 실행만 남긴다. 나머지 비교 실험은 지표만 저장한다.
        train(algo, seed=seed, episodes=EPISODES, out_dir=out_dir, verbose=False, save_model=(group == "main"),
              **kwargs)
    return f"{group}/{name}/seed{seed}", time.time() - start


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", nargs="*", default=list(EXPERIMENTS), choices=list(EXPERIMENTS))
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    jobs = []
    for group in args.groups:
        for name, kwargs in EXPERIMENTS[group].items():
            for seed in (MAIN_SEEDS if group == "main" else SEEDS):
                if not (ROOT / "results" / "runs" / group / name / f"seed{seed}" / "final.json").exists():
                    jobs.append((group, name, seed, kwargs))
    print(f"실행할 학습 {len(jobs)}개 (workers={args.workers})", flush=True)
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = [pool.submit(run_one, *job) for job in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            label, seconds = future.result()
            print(f"[{done}/{len(jobs)}] {label}  {seconds:.0f}s  (누적 {time.time() - start:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
