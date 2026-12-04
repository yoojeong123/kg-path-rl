"""학습 실행 한 번: 학습 -> 주기적으로 valid 평가 -> 마지막 정책을 test/test_new 에서 평가 -> 결과 저장.

out_dir 에 남는 파일
    curve.json   평가 시점별 학습 보상과 valid 지표 (학습 곡선)
    final.json   설정, 소요 시간, 최종 정책의 valid/test/test_new 지표(전체·홉별·유형별)
    model.*      학습된 모델 (Q-learning: model.json, DQN·REINFORCE: model.pt). save_model=False 면 저장하지 않는다
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .agents import make_agent
from .dataset import DEFAULT_DATA_DIR, load_dataset
from .evaluate import evaluate

MODEL_FILE = {"q_learning": "model.json", "dqn": "model.pt", "reinforce": "model.pt"}


def train(algo: str, seed: int = 0, episodes: int = 20_000, reward: str = "f1", step_penalty: float = 0.0,
          max_hops: int = 3, eval_every: int = 500, out_dir: Path | None = None,
          data_dir: Path = DEFAULT_DATA_DIR, verbose: bool = True, save_model: bool = True, **hparams) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)

    data = load_dataset(data_dir)
    env = data.make_env("train", reward=reward, max_hops=max_hops, step_penalty=step_penalty)
    # 평가는 학습 보상 종류와 무관하게 항상 같은 지표(exact, F1, 경로 정확도)로 한다.
    eval_envs = {split: data.make_env(split, max_hops=max_hops) for split in ("valid", "test", "test_new")}
    agent = make_agent(algo, env, seed, **hparams)
    env.reset(seed=seed)                       # 질문이 뽑히는 순서를 시드로 고정

    curve = [{"episode": 0, "train_reward": None, "train_exact": None,
              "valid": evaluate(agent, eval_envs["valid"])["summary"]}]
    rewards, exacts = [], []
    start = time.time()
    for episode in range(1, episodes + 1):
        obs, _ = env.reset()
        done, total = False, 0.0
        while not done:
            action = agent.act(obs, explore=True)
            next_obs, r, done, _, info = env.step(action)
            agent.observe(obs, action, r, next_obs, done)
            obs, total = next_obs, total + r
        agent.end_episode(episode / episodes)
        rewards.append(total)
        exacts.append(info["exact"])

        if episode % eval_every == 0:
            valid = evaluate(agent, eval_envs["valid"])["summary"]
            curve.append({"episode": episode, "train_reward": float(np.mean(rewards)),
                          "train_exact": float(np.mean(exacts)), "valid": valid})
            rewards, exacts = [], []
            if verbose:
                hops = " ".join(f"{valid[f'hop{h}']['exact']:.2f}" for h in (1, 2, 3))
                print(f"[{algo} seed {seed}] episode {episode:6d}  train reward {curve[-1]['train_reward']:.3f}  "
                      f"valid exact (1/2/3홉) {hops}  ({time.time() - start:.0f}s)", flush=True)
    train_time = time.time() - start

    final = {"algo": algo, "seed": seed, "episodes": episodes, "reward": reward, "step_penalty": step_penalty,
             "max_hops": max_hops, "hparams": hparams, "train_time_sec": train_time}
    for split, eval_env in eval_envs.items():
        final[split] = evaluate(agent, eval_env)
    if verbose:
        t, n = final["test"]["summary"], final["test_new"]["summary"]
        print(f"[{algo} seed {seed}] test exact {t['all']['exact']:.3f} (1/2/3홉 "
              + " ".join(f"{t[f'hop{h}']['exact']:.3f}" for h in (1, 2, 3))
              + f"), 경로 정확도 {t['all']['path_acc']:.3f} | 새 표현 exact {n['all']['exact']:.3f}", flush=True)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "curve.json", "w") as f:
            json.dump(curve, f)
        with open(out_dir / "final.json", "w") as f:
            json.dump(final, f, indent=1)
        if save_model:
            agent.save(out_dir / MODEL_FILE[algo])
    return final
