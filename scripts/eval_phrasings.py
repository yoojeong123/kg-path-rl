"""직접 쓴 새 질문 표현으로, 이미 학습된 에이전트와 기준선을 평가한다. (재학습 없음)

입력 파일: 한 줄에 '질문 유형 이름<TAB>새 템플릿'. 토픽 자리는 {e} 로 적는다. 빈 줄과 '#'로 시작하는 줄은 무시한다.
    movie_to_director	the person who directed {e} is who

각 템플릿을 그 유형의 test 토픽 전부에 적용해 질문을 만든다. 정답은 그 유형의 정답 경로를 KG에서 실행해 얻으므로,
템플릿의 뜻이 그 경로와 맞는지는 문장을 쓴 사람이 확인해야 한다 (results/tables/question_types.md 참고).
평가 대상은 results/runs/main 에 저장된 모델(알고리즘별 시드 10개)과 기준선 두 가지다.

사용 예
    python scripts/eval_phrasings.py data/my_phrasings.tsv
    python scripts/eval_phrasings.py --held-out     # 검산: 저장소의 새 표현 템플릿을 넣으면 test_new 결과와 같아야 한다

결과: results/custom_phrasings/<입력 파일 이름>.md, .json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.agents import ALGOS, make_agent  # noqa: E402
from kgpath.baselines import make_baseline  # noqa: E402
from kgpath.dataset import load_dataset  # noqa: E402
from kgpath.env import KGPathEnv  # noqa: E402
from kgpath.evaluate import evaluate  # noqa: E402
from kgpath.questions import QUESTION_TYPES, Question, mask_template  # noqa: E402
from kgpath.train import MODEL_FILE  # noqa: E402

RUNS = ROOT / "results" / "runs"
LABEL = {"q_learning": "Q-learning", "dqn": "DQN", "reinforce": "REINFORCE",
         "path_search": "전수 탐색 + 템플릿 매칭", "path_classifier": "경로 분류기 (지도학습)"}
CLASSIFIER_SEEDS = range(1, 11)


def read_templates(path: Path) -> list[tuple[str, str]]:
    names = {t.name for t in QUESTION_TYPES}
    pairs = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" not in line:
            raise SystemExit(f"{path}:{number}: '유형 이름<TAB>템플릿' 형식이 아닙니다: {line}")
        name, template = (part.strip() for part in line.split("\t", 1))
        if name not in names:
            raise SystemExit(f"{path}:{number}: 알 수 없는 질문 유형 '{name}'. results/tables/question_types.md 를 보세요.")
        if template.count("{e}") != 1:
            raise SystemExit(f"{path}:{number}: 템플릿에 토픽 자리 {{e}} 가 정확히 한 번 있어야 합니다: {template}")
        # 저장소의 템플릿과 같은 모양으로 맞춘다: 소문자, 문장부호 없음
        pairs.append((name, " ".join(re.sub(r"[?.!,;:\"]", " ", template.lower()).split())))
    if not pairs:
        raise SystemExit(f"{path}: 평가할 템플릿이 없습니다.")
    return pairs


def build_questions(data, pairs: list[tuple[str, str]]) -> list[Question]:
    """템플릿마다 그 유형의 test 토픽 전부에 대해 질문을 만든다 (scripts/make_questions.py 의 test_new 와 같은 방식)."""
    kg, types = data.kg, {t.name: t for t in QUESTION_TYPES}
    questions = []
    for name, template in pairs:
        qtype = types[name]
        path = [kg.action_id[r] for r in qtype.path]
        for topic in [q.topic for q in data.questions["test"] if q.qtype == name]:
            answers = kg.follow(kg.ent2id[topic], path)
            questions.append(Question(text=template.replace("{e}", f"[{topic}]"), topic=topic,
                                      answers=sorted(kg.entities[a] for a in answers),
                                      template=mask_template(template), qtype=name, path=list(qtype.path)))
    return questions


def mean_ci(values) -> tuple[float, float | None]:
    from scipy import stats
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float(x.mean()), None
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def fmt(mc) -> str:
    return f"{mc[0] * 100:.1f}" if mc[1] is None else f"{mc[0] * 100:.1f} ± {mc[1] * 100:.1f}"


def evaluate_all(data, env: KGPathEnv) -> dict[str, list[dict]]:
    """방법 이름 -> 시드(실행)별 evaluate() 결과."""
    results: dict[str, list[dict]] = {}
    for algo in ALGOS:
        results[algo] = []
        for run_dir in sorted((RUNS / "main" / algo).glob("seed*"), key=lambda p: int(p.name[4:])):
            agent = make_agent(algo, env)
            agent.load(run_dir / MODEL_FILE[algo])
            results[algo].append(evaluate(agent, env))
    train = data.questions["train"]
    results["path_search"] = [evaluate(make_baseline("path_search", data.kg, data.encoder).fit(train), env)]
    results["path_classifier"] = [
        evaluate(make_baseline("path_classifier", data.kg, data.encoder, seed).fit(train), env)
        for seed in CLASSIFIER_SEEDS]
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", type=Path, help="'유형 이름<TAB>템플릿' 줄로 된 파일")
    ap.add_argument("--held-out", action="store_true", help="저장소의 새 표현 템플릿(test_new)으로 검산한다")
    args = ap.parse_args()
    if args.held_out == (args.file is not None):
        ap.error("파일 하나를 주거나 --held-out 중 하나만 쓰세요.")

    data = load_dataset()
    if args.held_out:
        pairs, stem = [(t.name, t.templates[-1]) for t in QUESTION_TYPES], "held_out"
    else:
        pairs, stem = read_templates(args.file), args.file.stem
    questions = build_questions(data, pairs)
    env = KGPathEnv(data.kg, questions, data.encoder)
    results = evaluate_all(data, env)

    vocab = set(data.encoder.vocab)
    seen_templates = set(data.encoder.templates)
    methods = list(results)
    hops = [f"hop{h}" for h in sorted({q.hops for q in questions})]
    summary = {m: {"n_runs": len(runs)} | {scope: mean_ci([r["summary"][scope]["exact"] for r in runs])
                                           for scope in ["all"] + hops} for m, runs in results.items()}
    lines = [f"# 직접 쓴 질문 표현 평가: {stem}", "",
             f"템플릿 {len(pairs)}개, 질문 {len(questions)}개 (유형별 test 토픽 전부). EM(%), 평균 ± 95% 신뢰구간(시드).", "",
             "| 방법 | 실행 수 | 전체 EM | " + " | ".join(f"{h[3:]}홉 EM" for h in hops) + " |",
             "|---|---|---|" + "---|" * len(hops)]
    for m in methods:
        scores = " | ".join(fmt(summary[m][s]) for s in ["all"] + hops)
        lines.append(f"| {LABEL[m]} | {summary[m]['n_runs']} | {scores} |")

    lines += ["", "## 템플릿별 결과", "",
              "| 유형 | 템플릿 | 모르는 단어 | " + " | ".join(LABEL[m] for m in methods) + " | DQN이 가장 자주 고른 경로 (정답 경로) |",
              "|---|---|---|" + "---|" * len(methods) + "---|"]
    per_template = []
    types = {t.name: t for t in QUESTION_TYPES}
    for name, template in pairs:
        masked = mask_template(template)
        unknown = [w for w in masked.split() if w not in vocab]
        em = {m: float(np.mean([r["by_type"][name]["exact"] for r in runs])) for m, runs in results.items()} \
            if len([p for p in pairs if p[0] == name]) == 1 else None
        if em is None:      # 한 유형에 템플릿이 여러 개면 유형별 집계를 나눌 수 없으므로 템플릿만 따로 다시 평가한다
            mine = [q for q in questions if q.template == masked and q.qtype == name]
            sub_env = KGPathEnv(data.kg, mine, data.encoder)
            em = {m: float(np.mean([r["summary"]["all"]["exact"] for r in runs]))
                  for m, runs in evaluate_all(data, sub_env).items()}
            dqn_paths = None
        else:
            dqn_paths = Counter(r["by_type"][name]["top_path"] for r in results["dqn"]).most_common(1)[0][0]
        gold = " > ".join(types[name].path)
        note = "학습에 쓰인 템플릿과 같음" if masked in seen_templates else (", ".join(unknown) or "없음")
        per_template.append({"qtype": name, "template": template, "unknown_words": unknown,
                             "seen_in_training": masked in seen_templates, "exact": em, "dqn_top_path": dqn_paths})
        lines.append(f"| {name.replace('_to_', ' → ')} | {template.replace('{e}', '[E]')} | {note} | "
                     + " | ".join(f"{em[m] * 100:.1f}" for m in methods)
                     + f" | {dqn_paths or '–'} ({gold}) |")

    out_dir = ROOT / "results" / "custom_phrasings"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / f"{stem}.json").write_text(json.dumps(
        {"templates": len(pairs), "questions": len(questions), "summary": summary, "per_template": per_template},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n저장: {out_dir / (stem + '.md')}")


if __name__ == "__main__":
    main()
