"""results/runs 의 실행 결과를 모아 표(results/tables)와 그림(results/figures), 요약(results/summary.json)을 만든다.

모든 수치는 시드별 결과의 평균과 95% 신뢰구간(t-분포, 평균 ± t * s / sqrt(n))으로 보고한다.

사용법:  python scripts/analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kgpath.dataset import load_dataset  # noqa: E402
from kgpath.questions import QUESTION_TYPES  # noqa: E402

RUNS = ROOT / "results" / "runs"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"

ALGOS = ("q_learning", "dqn", "reinforce")
LABEL = {"random": "Random", "q_learning": "Q-learning", "dqn": "DQN", "reinforce": "REINFORCE"}
THRESHOLD = 0.95          # 표본 효율: valid 정답률이 처음 이 값에 도달한 에피소드

# ---- 그림 스타일 (색은 알고리즘마다 고정: 어느 그림에서나 같은 알고리즘은 같은 색) ----
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"q_learning": "#2a78d6", "dqn": "#eb6834", "reinforce": "#1baf7a", "random": "#898781"}
DPI = 200
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "figure.dpi": DPI, "savefig.dpi": DPI,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.major.size": 0, "ytick.major.size": 0, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


# ============================================================ 집계 도구
def mean_ci(values, confidence: float = 0.95) -> tuple[float, float | None]:
    """평균과 신뢰구간 반폭. 값이 하나뿐이면 반폭은 None."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2:
        return float(x.mean()), None
    return float(x.mean()), float(stats.t.ppf(0.5 + confidence / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def load(group: str, name: str, seeds=None) -> list[dict]:
    """한 조건의 시드별 결과. 각 원소는 final.json 내용에 'curve'(있으면)를 더한 것."""
    runs = []
    for d in sorted((RUNS / group / name).glob("seed*"), key=lambda p: int(p.name[4:])):
        if seeds is not None and int(d.name[4:]) not in seeds:
            continue
        if not (d / "final.json").exists():
            continue
        run = json.loads((d / "final.json").read_text())
        if (d / "curve.json").exists():
            run["curve"] = json.loads((d / "curve.json").read_text())
        runs.append(run)
    return runs


def episodes_to_threshold(run: dict) -> float:
    for point in run["curve"]:
        if point["valid"]["all"]["exact"] >= THRESHOLD:
            return float(point["episode"])
    return float("nan")


def describe(runs: list[dict]) -> dict:
    """한 조건의 요약: split·범위·지표별 [평균, CI], 학습 시간, 표본 효율."""
    out: dict = {"n": len(runs)}
    for split in ("valid", "test", "test_new"):
        out[split] = {scope: {m: mean_ci([r[split]["summary"][scope][m] for r in runs])
                              for m in ("exact", "f1", "path_acc", "path_len")}
                      for scope in ("all", "hop1", "hop2", "hop3")}
    if runs and "curve" in runs[0]:
        out["train_time"] = mean_ci([r["train_time_sec"] for r in runs])
        reach = np.array([episodes_to_threshold(r) for r in runs])
        ok = ~np.isnan(reach)
        out["to_threshold"] = {"reached": int(ok.sum()), "mean_ci": mean_ci(reach[ok]) if ok.any() else None}
    return out


def fmt(mc, pct: bool = True, digits: int = 1) -> str:
    mean, ci = mc
    scale = 100 if pct else 1
    if ci is None:
        return f"{mean * scale:.{digits}f}"
    return f"{mean * scale:.{digits}f} ± {ci * scale:.{digits}f}"


def reach_text(s: dict, with_ci: bool = False) -> str:
    """'valid 정답률 95% 도달 에피소드'를 표에 넣을 문자열로. 예: 3,250 ± 386 (10/10), 미도달 (0/5)."""
    reach = s.get("to_threshold")
    if not reach:
        return "–"
    if not reach["reached"]:
        return f"미도달 (0/{s['n']})"
    mean, ci = reach["mean_ci"]
    spread = f" ± {ci:,.0f}" if with_ci and ci is not None else ""
    return f"{mean:,.0f}{spread} ({reach['reached']}/{s['n']})"


def write_table(name: str, header: list[str], rows: list[list[str]]) -> None:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    (TABLES / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (TABLES / f"{name}.csv").write_text("\n".join(",".join(c.replace(",", ";") for c in r) for r in [header] + rows)
                                        + "\n", encoding="utf-8")


# ============================================================ 그림 도구
def style_axis(ax, ygrid: bool = True) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if ygrid:
        ax.grid(axis="y")
        ax.set_axisbelow(True)


def rounded_bars(ax, xs, heights, width: float, color: str, radius_px: float = 8.0) -> None:
    """위쪽 끝만 둥글고 기준선 쪽은 각진 막대. 축 범위와 그림 크기를 확정한 뒤에 호출해야 한다."""
    ax.figure.canvas.draw()
    box = ax.get_window_extent()
    x_per_px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / box.width
    y_per_px = (ax.get_ylim()[1] - ax.get_ylim()[0]) / box.height
    r = radius_px * x_per_px
    for x, h in zip(xs, heights):
        if h <= 0:
            continue
        drop = min(h, 2 * radius_px * y_per_px)          # 둥근 아래 모서리를 기준선 아래로 내려 잘라낸다
        patch = FancyBboxPatch((x - width / 2, -drop), width, h + drop, boxstyle=f"round,pad=0,rounding_size={r}",
                               mutation_aspect=y_per_px / x_per_px, facecolor=color, edgecolor="none", zorder=3)
        ax.add_patch(patch)
        patch.set_clip_path(Rectangle((x - width, 0), 2 * width, h + 1, transform=ax.transData))


def error_bars(ax, xs, means, cis) -> None:
    ax.errorbar(xs, means, yerr=cis, fmt="none", ecolor=INK2, elinewidth=1.0, capsize=2.5, capthick=1.0, zorder=4)


def save(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


# ============================================================ 1) 알고리즘 비교
def fig_learning_curves(main: dict[str, list[dict]], random_level: dict[str, float]) -> None:
    scopes = [("all", "All questions"), ("hop1", "1-hop"), ("hop2", "2-hop"), ("hop3", "3-hop")]
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.9), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.80, bottom=0.17, wspace=0.08)
    for ax, (scope, title) in zip(axes, scopes):
        style_axis(ax)
        ax.axhline(random_level[scope], color=COLOR["random"], linewidth=1.2, zorder=2)
        for algo in ALGOS:
            episodes = np.array([p["episode"] for p in main[algo][0]["curve"]]) / 1000
            values = np.array([[p["valid"][scope]["exact"] for p in run["curve"]] for run in main[algo]])
            mean = values.mean(axis=0)
            ci = stats.t.ppf(0.975, len(values) - 1) * values.std(axis=0, ddof=1) / np.sqrt(len(values))
            ax.fill_between(episodes, mean - ci, np.minimum(mean + ci, 1.0), color=COLOR[algo], alpha=0.14,
                            linewidth=0, zorder=2)
            ax.plot(episodes, mean, color=COLOR[algo], linewidth=2, solid_joinstyle="round",
                    solid_capstyle="round", zorder=3)
            ax.plot(episodes[-1], mean[-1], "o", color=COLOR[algo], markersize=7, markeredgecolor=SURFACE,
                    markeredgewidth=1.6, zorder=4)
        ax.set_title(title)
        ax.set_xlim(0, episodes[-1] * 1.03)
        ax.set_ylim(0, 1.03)
        ax.set_xticks([0, 5, 10, 15, 20])
        ax.set_xlabel("Training episodes (thousands)")
    axes[0].set_ylabel("Exact match on validation")
    handles = [plt.Line2D([], [], color=COLOR[a], linewidth=2, label=LABEL[a]) for a in ALGOS]
    handles.append(plt.Line2D([], [], color=COLOR["random"], linewidth=1.2, label="Random policy"))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 1.0), ncol=4, handlelength=1.6,
               columnspacing=1.6)
    save(fig, "learning_curves")


def fig_test_by_hop(summary: dict) -> None:
    order = ("random",) + ALGOS
    scopes = [("hop1", "1-hop"), ("hop2", "2-hop"), ("hop3", "3-hop"), ("all", "All")]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    fig.subplots_adjust(left=0.095, right=0.99, top=0.84, bottom=0.12)
    style_axis(ax)
    width, gap = 0.17, 0.03
    ax.set_xlim(-0.5, len(scopes) - 0.5)
    ax.set_ylim(0, 1.08)
    for j, algo in enumerate(order):
        xs = np.arange(len(scopes)) + (j - 1.5) * (width + gap)
        means = [summary[algo]["test"][s]["exact"][0] for s, _ in scopes]
        cis = [summary[algo]["test"][s]["exact"][1] for s, _ in scopes]
        rounded_bars(ax, xs, means, width, COLOR[algo])
        error_bars(ax, xs, means, cis)
    ax.set_xticks(range(len(scopes)), [label for _, label in scopes])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Exact match on test")
    handles = [Rectangle((0, 0), 1, 1, color=COLOR[a], label=LABEL[a]) for a in order]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.085, 1.0), ncol=4, handlelength=1.0,
               handleheight=0.9, columnspacing=1.6)
    save(fig, "test_by_hop")


def tint(color: str, amount: float = 0.55) -> str:
    """색을 배경색 쪽으로 섞어 옅게 만든다 (같은 대상의 두 번째 조건 표시용)."""
    c, bg = matplotlib.colors.to_rgb(color), matplotlib.colors.to_rgb(SURFACE)
    return matplotlib.colors.to_hex([(1 - amount) * a + amount * b for a, b in zip(c, bg)])


def fig_generalization(summary: dict) -> None:
    """학습 때 본 표현(test)과 처음 보는 표현(test_new)에서의 정답률. 진한 막대 = 본 표현, 옅은 막대 = 새 표현."""
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    fig.subplots_adjust(left=0.125, right=0.99, top=0.95, bottom=0.2)
    style_axis(ax)
    width, gap = 0.3, 0.04
    ax.set_xlim(-0.6, len(ALGOS) - 0.4)
    ax.set_ylim(0, 1.12)
    ticks, tick_labels = [], []
    for i, algo in enumerate(ALGOS):
        for k, (split, label) in enumerate((("test", "seen"), ("test_new", "new"))):
            x = i + (k - 0.5) * (width + gap)
            mean, ci = summary[algo][split]["all"]["exact"]
            rounded_bars(ax, [x], [mean], width, COLOR[algo] if k == 0 else tint(COLOR[algo]))
            error_bars(ax, [x], [mean], [ci])
            ax.text(x, mean + ci + 0.025, f"{mean * 100:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
            ticks.append(x)
            tick_labels.append(label)
        ax.text(i, -0.13, LABEL[algo], ha="center", va="top", fontsize=9, color=INK, transform=ax.get_xaxis_transform())
    ax.set_xticks(ticks, tick_labels)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylabel("Exact match on test")
    save(fig, "generalization")


# ============================================================ 2) 보상 설계
def fig_reward(reward: dict) -> None:
    rewards = ("f1", "exact", "hit")
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.9), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.86, bottom=0.17, wspace=0.08)
    for ax, algo in zip(axes, ALGOS):
        style_axis(ax)
        ax.set_xlim(-0.6, 2.6)
        ax.set_ylim(0, 1.14)
        means = [reward[algo][r]["test"]["all"]["exact"][0] for r in rewards]
        cis = [reward[algo][r]["test"]["all"]["exact"][1] for r in rewards]
        rounded_bars(ax, range(3), means, 0.36, COLOR[algo])
        error_bars(ax, range(3), means, cis)
        for x, (m, c) in enumerate(zip(means, cis)):
            ax.text(x, m + c + 0.025, f"{m * 100:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        ax.set_xticks(range(3), ["F1", "Exact", "Hit"])
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(LABEL[algo])
        ax.set_xlabel("Training reward")
    axes[0].set_ylabel("Exact match on test")
    save(fig, "reward_design")


# ============================================================ 3) 하이퍼파라미터 민감도
def fig_hparams(panels: list[dict]) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(2.3 * len(panels), 2.9), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.995, top=0.86, bottom=0.17, wspace=0.10)
    for ax, panel in zip(axes, panels):
        style_axis(ax)
        n = len(panel["values"])
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylim(0, 1.14)
        means = [v["test"]["all"]["exact"][0] for v in panel["values"].values()]
        cis = [v["test"]["all"]["exact"][1] for v in panel["values"].values()]
        rounded_bars(ax, range(n), means, 0.34, COLOR[panel["algo"]])
        error_bars(ax, range(n), means, cis)
        for x, (m, c) in enumerate(zip(means, cis)):
            ax.text(x, m + c + 0.025, f"{m * 100:.1f}", ha="center", va="bottom", fontsize=8, color=INK)
        labels = [f"{v}*" if v == panel["default"] else v for v in panel["values"]]
        ax.set_xticks(range(n), labels)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(LABEL[panel["algo"]])
        ax.set_xlabel(panel["label"])
    axes[0].set_ylabel("Exact match on test")
    save(fig, "hyperparameters")


# ============================================================ 4) 질문 유형별 정답률
def fig_by_type(main: dict[str, list[dict]]) -> dict:
    names = [t.name for t in QUESTION_TYPES]
    grid = np.array([[np.mean([r["test"]["by_type"][n]["exact"] for r in main[a]]) for a in ALGOS] for n in names])
    fig, ax = plt.subplots(figsize=(5.6, 6.6))
    fig.subplots_adjust(left=0.50, right=0.98, top=0.95, bottom=0.02)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#cde2fb", "#3987e5", "#0d366b"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(names)):
        for j in range(len(ALGOS)):
            ax.text(j, i, f"{grid[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if grid[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(ALGOS)), [LABEL[a] for a in ALGOS])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(names)), [n.replace("_to_", " → ") for n in names])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(ALGOS)), minor=True)       # 칸 사이를 배경색 2px 틈으로 구분
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for y in (7.5, 16.5):                                         # 1홉 / 2홉 / 3홉 경계
        ax.axhline(y, color=SURFACE, linewidth=6)
    save(fig, "by_question_type")
    return {n: {a: float(grid[i, j]) for j, a in enumerate(ALGOS)} for i, n in enumerate(names)}


# ============================================================ 5) KG 위의 탐색 예시
def fig_path_example(data) -> dict:
    """2홉 질문 하나를 골라 토픽 -> 영화들 -> 답으로 이어지는 탐색 과정을 그린다."""
    kg = data.kg
    a_inv, d = kg.action_id["starred_actors^-1"], kg.action_id["directed_by"]
    question = next(q for q in data.questions["test"] if q.qtype == "actor_to_movie_to_director"
                    and len(kg.adj[a_inv][kg.ent2id[q.topic]]) == 3 and len(q.answers) == 3)
    topic = kg.ent2id[question.topic]
    movies = sorted(kg.adj[a_inv][topic], key=lambda m: kg.entities[m])
    answers = list(dict.fromkeys(x for m in movies for x in kg.adj[d][m]))     # 영화 순서대로 (화살표가 엇갈리지 않게)

    fig, ax = plt.subplots(figsize=(8.6, 3.1))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")
    ys = [3.1, 2.0, 0.9]
    pos = {topic: (1.3, 2.0)} | {m: (5.0, y) for m, y in zip(movies, ys)} | {e: (8.7, y) for e, y in zip(answers, ys)}
    fill = {topic: "#cde2fb"} | {m: "#f0efec" for m in movies} | {e: "#cde2fb" for e in answers}
    for m in movies:
        ax.annotate("", xy=(pos[m][0] - 1.05, pos[m][1]), xytext=(pos[topic][0] + 1.0, pos[topic][1]),
                    arrowprops=dict(arrowstyle="-|>", color=COLOR["q_learning"], linewidth=1.6, shrinkA=0, shrinkB=0))
        for e in kg.adj[d][m]:
            ax.annotate("", xy=(pos[e][0] - 1.05, pos[e][1]), xytext=(pos[m][0] + 1.05, pos[m][1]),
                        arrowprops=dict(arrowstyle="-|>", color=COLOR["q_learning"], linewidth=1.6, shrinkA=0,
                                        shrinkB=0))
    for e, (x, y) in pos.items():
        ax.add_patch(FancyBboxPatch((x - 1.0, y - 0.27), 2.0, 0.54, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=fill[e], edgecolor="none"))
        ax.text(x, y, kg.entities[e], ha="center", va="center", fontsize=8.5, color=INK)
    for x, text in ((1.3, "Topic entity"), (5.0, "After hop 1"), (8.7, "After hop 2 = answer set")):
        ax.text(x, 3.72, text, ha="center", va="center", fontsize=8.5, color=INK2, fontweight="bold")
    ax.text(3.15, 0.25, "action 1: starred_actors⁻¹", ha="center", fontsize=8.5, color=INK2)
    ax.text(6.85, 0.25, "action 2: directed_by", ha="center", fontsize=8.5, color=INK2)
    ax.text(8.7, 0.25, "action 3: STOP", ha="center", fontsize=8.5, color=INK2)
    save(fig, "path_example")
    return {"question": question.text, "topic": question.topic, "path": question.path, "answers": question.answers,
            "movies": [{"movie": kg.entities[m], "directors": [kg.entities[e] for e in kg.adj[d][m]]} for m in movies]}


# ============================================================ 6) 탐색 공간 크기, 경로 오류
def count_paths(kg, topic: int, max_hops: int = 3) -> int:
    """토픽에서 출발해 끝까지 비지 않고 이어지는 관계 경로(길이 1~max_hops)의 수 = 에이전트가 낼 수 있는 답안의 수."""
    def expand(frontier: set[int], depth: int) -> int:
        total = 0
        for relation in range(kg.num_relations):
            nxt = kg.move(frontier, relation) - {topic}
            if nxt:
                total += 1 + (expand(nxt, depth + 1) if depth + 1 < max_hops else 0)
        return total
    return expand({topic}, 0)


def search_space(data) -> dict:
    kg, out = data.kg, {}
    for h in (1, 2, 3):
        counts = [count_paths(kg, kg.ent2id[q.topic]) for q in data.questions["test"] if q.hops == h]
        out[f"hop{h}"] = float(np.mean(counts))
    out["all"] = float(np.mean([count_paths(kg, kg.ent2id[q.topic]) for q in data.questions["test"]]))
    return out


def path_errors(data) -> dict:
    """main 실험의 저장된 모델을 다시 불러 test 질문마다 고른 경로를 정답 경로와 비교한다.

    알고리즘별로 '경로가 다른 에피소드 수', 그중 답은 맞은 비율, 가장 흔한 (질문 유형, 고른 경로)를 돌려준다.
    """
    from collections import Counter

    from kgpath.agents import make_agent
    from kgpath.evaluate import run_episode
    from kgpath.train import MODEL_FILE

    def swapped(path: list[str]) -> set[tuple[str, ...]]:
        """정답 경로에서 감독 관계와 작가 관계를 한 군데 이상 맞바꾼 경로들."""
        other = {"directed_by": "written_by", "written_by": "directed_by"}
        variants = {()}
        for rel in path:
            base, inv = rel.replace("^-1", ""), rel.endswith("^-1")
            choices = [rel] + ([other[base] + ("^-1" if inv else "")] if base in other else [])
            variants = {v + (c,) for v in variants for c in choices}
        return variants - {tuple(path)}

    env = data.make_env("test")
    out = {}
    for algo in ALGOS:
        counter, wrong, exact, total, swaps = Counter(), 0, 0.0, 0, 0
        for run_dir in sorted((RUNS / "main" / algo).glob("seed*")):
            agent = make_agent(algo, env)
            agent.load(run_dir / MODEL_FILE[algo])
            for i, question in enumerate(env.questions):
                info = run_episode(agent, env, i)
                total += 1
                if not info["path_correct"]:
                    wrong += 1
                    exact += info["exact"]
                    counter[(question.qtype, " > ".join(info["path"]))] += 1
                    swaps += tuple(info["path"]) in swapped(question.path)
        out[algo] = {"episodes": total, "wrong": wrong, "wrong_but_exact": exact, "director_writer_swaps": swaps,
                     "top": [{"qtype": t, "path": path, "count": c} for (t, path), c in counter.most_common(5)]}
    return out


def new_phrasing_by_type(main: dict[str, list[dict]]) -> dict:
    """새 표현(test_new)에서의 유형별 정답률과, 유형별로 가장 자주 고른 경로(시드 다수결)."""
    out = {}
    for t in QUESTION_TYPES:
        row = {"template": t.templates[-1].replace("{e}", "<e>"), "gold": " > ".join(t.path)}
        for algo, runs in main.items():
            paths = [r["test_new"]["by_type"][t.name]["top_path"] for r in runs]
            common = max(set(paths), key=paths.count)
            row[algo] = {"exact": float(np.mean([r["test_new"]["by_type"][t.name]["exact"] for r in runs])),
                         "top_path": common, "top_path_seeds": paths.count(common)}
        out[t.name] = row
    return out


def q_value_example(data) -> dict:
    """Q-learning(seed 1)이 '감독 -> 영화 -> 장르' 질문의 첫 단계에서 배운 Q값. 경로 오류의 원인을 보여 주는 예."""
    table = json.loads((RUNS / "main" / "q_learning" / "seed1" / "model.json").read_text())
    template = sorted(q.template for q in data.questions["train"] if q.qtype == "director_to_movie_to_genre")[0]
    q0 = table[str(data.encoder.template_id(template))]
    actions = ("directed_by^-1", "written_by^-1", "starred_actors^-1")
    return {"template": template, "q": {a: float(q0[data.kg.action_id[a]]) for a in actions}}


# ============================================================ 추가 검증 (기준선, 입력 표현, 검정, 미학습 토픽)
def seed_values(runs: list[dict], split: str = "test", scope: str = "all", metric: str = "exact") -> list[float]:
    return [r[split]["summary"][scope][metric] for r in runs]


def welch(a: list[float], b: list[float]) -> dict:
    """두 조건의 시드별 값에 대한 Welch t-검정(양측). diff는 평균 차이(a - b). 두 쪽 모두 분산이 0이면 p는 None."""
    out = {"diff": float(np.mean(a) - np.mean(b)), "n": [len(a), len(b)], "t": None, "p": None}
    if np.std(a) > 0 or np.std(b) > 0:
        t, p = stats.ttest_ind(a, b, equal_var=False)
        out["t"], out["p"] = float(t), float(p)
    return out


def p_text(p: float | None) -> str:
    if p is None:
        return "–"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def unseen_topic_subset(data) -> dict:
    """test 질문을 토픽 엔티티가 학습 질문의 토픽으로 쓰였는지에 따라 둘로 나눠 main 모델의 정답률을 비교한다.

    데이터 분할은 (질문 유형, 토픽) 쌍 단위라서, test 질문의 토픽이 다른 유형의 학습 질문에는 나올 수 있다.
    '학습에서 토픽으로 한 번도 쓰이지 않은 엔티티'만 모은 부분집합에서도 성능이 같은지 확인한다.
    """
    from kgpath.agents import make_agent
    from kgpath.evaluate import run_episode
    from kgpath.train import MODEL_FILE

    train_topics = {q.topic for q in data.questions["train"]}
    out: dict = {"train_topics": len(train_topics)}
    for split in ("test", "test_new"):
        env = data.make_env(split)
        unseen = np.array([q.topic not in train_topics for q in env.questions])
        result = {"n_unseen": int(unseen.sum()), "n_seen": int((~unseen).sum()),
                  "unseen_topics": len({q.topic for q in env.questions if q.topic not in train_topics})}
        for algo in ALGOS:
            per_seed = {"unseen": [], "seen": []}
            for run_dir in sorted((RUNS / "main" / algo).glob("seed*"), key=lambda p: int(p.name[4:])):
                agent = make_agent(algo, env)
                agent.load(run_dir / MODEL_FILE[algo])
                exact = np.array([run_episode(agent, env, i)["exact"] for i in range(len(env.questions))])
                per_seed["unseen"].append(float(exact[unseen].mean()))
                per_seed["seen"].append(float(exact[~unseen].mean()))
            result[algo] = {k: mean_ci(v) for k, v in per_seed.items()}
        out[split] = result
    return out


def question_type_table() -> list[list[str]]:
    """질문 유형마다 정답 경로와 템플릿을 한눈에 보는 표. 템플릿의 뜻이 경로와 맞는지 사람이 검토하기 위한 것."""
    rows = []
    for t in QUESTION_TYPES:
        seen = "<br>".join(x.replace("{e}", "[E]") for x in t.templates[:-1])
        rows.append([t.name.replace("_to_", " → "), " > ".join(t.path), seen, t.templates[-1].replace("{e}", "[E]")])
    return rows


def extra_validation(data, summary: dict, main_runs: dict[str, list[dict]]) -> None:
    seeds = range(1, 6)
    # ---- 5) 강화학습을 쓰지 않는 기준선
    base_runs = {name: load("baselines", name) for name in ("path_search", "path_classifier")}
    summary["baselines"] = {}
    for name, runs in base_runs.items():
        s = describe(runs)
        s["fit_time"] = mean_ci([r["fit_time_sec"] for r in runs])
        s["info"] = runs[0]["info"]
        summary["baselines"][name] = s
    label = {"random": "무작위 정책", "path_search": "전수 탐색 + 템플릿 매칭 (비RL)",
             "path_classifier": "경로 분류기 (지도학습)", **{a: LABEL[a] + " (RL)" for a in ALGOS}}
    supervision = {"random": "–", "path_search": "정답 집합", "path_classifier": "정답 경로 라벨",
                   **{a: "정답 집합 (보상)" for a in ALGOS}}
    rows = []
    for name in ("random", "path_search", "path_classifier") + ALGOS:
        s = summary["baselines"][name] if name in summary["baselines"] else summary["main"][name]
        seconds = s.get("fit_time") or s.get("train_time")
        rows.append([label[name], supervision[name], str(s["n"])]
                    + [fmt(s["test"]["all"][m]) for m in ("exact", "f1", "path_acc")]
                    + [fmt(s["test_new"][k]["exact"]) for k in ("all", "hop1", "hop2", "hop3")]
                    + [fmt(seconds, pct=False) if seconds else "–"])
    write_table("baselines", ["방법", "학습에 쓰는 감독 신호", "시드 수", "test EM", "test F1", "경로 정확도", "새 표현 EM",
                              "새 표현 1홉", "새 표현 2홉", "새 표현 3홉", "학습 시간(초)"], rows)

    # ---- 6) 입력 표현: 같은 DQN에 템플릿 번호 one-hot을 준 경우
    summary["representation"] = {"dqn-template": describe(load("representation", "dqn-template"))}
    rep = {"Q-learning | 템플릿 번호 (표)": summary["main"]["q_learning"],
           "DQN | 템플릿 번호 one-hot": summary["representation"]["dqn-template"],
           "DQN | bag-of-words (기본)": summary["main"]["dqn"],
           "REINFORCE | bag-of-words (기본)": summary["main"]["reinforce"]}
    rows = [name.split(" | ") + [fmt(s["test"]["all"]["exact"]), fmt(s["test"]["all"]["path_acc"]),
                                fmt(s["test_new"]["all"]["exact"]), reach_text(s, with_ci=True)]
            for name, s in rep.items()]
    write_table("representation", ["알고리즘", "질문 표현", "test EM", "경로 정확도", "새 표현 EM",
                                   f"valid EM {THRESHOLD:.0%} 도달 에피소드"], rows)

    # ---- 7) 평균 차이의 Welch t-검정 (시드별 값, 양측, 다중 비교 보정 없음)
    rep_runs = load("representation", "dqn-template")
    tests = [("DQN − REINFORCE", "test EM", seed_values(main_runs["dqn"]), seed_values(main_runs["reinforce"])),
             ("DQN − REINFORCE", "새 표현 EM", seed_values(main_runs["dqn"], "test_new"),
              seed_values(main_runs["reinforce"], "test_new")),
             ("DQN − Q-learning", "test EM", seed_values(main_runs["dqn"]), seed_values(main_runs["q_learning"])),
             ("DQN(템플릿 one-hot) − Q-learning", "test EM", seed_values(rep_runs), seed_values(main_runs["q_learning"])),
             ("DQN(템플릿 one-hot) − DQN(bag-of-words)", "test EM", seed_values(rep_runs), seed_values(main_runs["dqn"])),
             ("DQN − 경로 분류기", "새 표현 EM", seed_values(main_runs["dqn"], "test_new"),
              seed_values(base_runs["path_classifier"], "test_new"))]
    for algo in ALGOS:
        tests.append((f"{LABEL[algo]}: F1 보상 − Exact 보상", "test EM", seed_values(load("main", algo, seeds)),
                      seed_values(load("reward", f"{algo}-exact"))))
    tests.append(("DQN 학습률 0.0003 − 0.003", "새 표현 EM", seed_values(load("dqn_lr", "lr=0.0003"), "test_new"),
                  seed_values(load("dqn_lr", "lr=0.003"), "test_new")))
    summary["significance"] = [{"comparison": c, "metric": m} | welch(a, b) for c, m, a, b in tests]
    rows = [[t["comparison"], t["metric"], f"{t['n'][0]} / {t['n'][1]}", f"{t['diff'] * 100:+.1f}",
             "–" if t["p"] is None else f"{t['t']:.2f}", p_text(t["p"])] for t in summary["significance"]]
    write_table("significance", ["비교 (앞 − 뒤)", "지표", "시드 수", "평균 차이(%p)", "t", "p (양측)"], rows)

    # ---- 8) 학습에서 토픽으로 쓰이지 않은 엔티티만 모은 부분집합
    summary["unseen_topics"] = unseen_topic_subset(data)
    rows = []
    for split, name in (("test", "기존 표현 (test)"), ("test_new", "새 표현 (test_new)")):
        u = summary["unseen_topics"][split]
        for algo in ALGOS:
            rows.append([name, LABEL[algo], f"{fmt(u[algo]['unseen'])} (n={u['n_unseen']})",
                         f"{fmt(u[algo]['seen'])} (n={u['n_seen']})"])
    write_table("unseen_topics", ["질문 세트", "알고리즘", "토픽이 학습에 없던 질문의 EM",
                                  "토픽이 다른 유형의 학습 질문에 있던 질문의 EM"], rows)

    # ---- 9) 질문 유형·정답 경로·템플릿 목록 (사람이 뜻을 검토하기 위한 표)
    write_table("question_types", ["질문 유형", "정답 경로", "학습·평가용 템플릿", "새 표현 템플릿 (test_new)"],
                question_type_table())


# ============================================================ main
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = load_dataset()
    summary: dict = {"threshold": THRESHOLD}

    # ---- 데이터 통계
    kg = data.kg
    movies = {h for h, _, _ in kg.triples}
    summary["data"] = {
        "movies": len(movies), "entities": len(kg.entities), "triples": len(kg.triples),
        "triples_by_relation": {r: sum(t[1] == r for t in kg.triples) for r in kg.relations},
        "questions": {s: {"total": len(qs)} | {f"hop{h}": sum(q.hops == h for q in qs) for h in (1, 2, 3)}
                      for s, qs in data.questions.items()},
        "question_types": len(QUESTION_TYPES), "train_templates": len(data.encoder.templates),
        "vocab": len(data.encoder.vocab), "num_actions": kg.num_actions,
        "entities_by_type": {
            "movie": len(movies),
            "person": len({t for _, r, t in kg.triples if r in ("directed_by", "written_by", "starred_actors")}),
            "genre": len({t for _, r, t in kg.triples if r == "has_genre"}),
            "year": len({t for _, r, t in kg.triples if r == "release_year"}),
        },
        "state_dim": len(data.encoder.vocab) + 3 * (kg.num_actions + 1) + 4 + kg.num_actions,
        # 감독이 각본도 쓴 영화 수: '감독 경로'와 '작가 경로'의 보상이 비슷해지는 원인
        "movies_director_is_writer": sum(
            bool({t for h, r, t in kg.triples if h == m and r == "directed_by"}
                 & {t for h, r, t in kg.triples if h == m and r == "written_by"}) for m in movies),
        "paths_per_question": search_space(data),
        "multi_answer_share": float(np.mean([len(q.answers) > 1 for q in data.questions["test"]])),
        "examples": {f"hop{h}": next({"text": q.text, "path": q.path, "answers": q.answers}
                                    for q in data.questions["test"] if q.hops == h and 2 <= len(q.answers) <= 3)
                     for h in (1, 2, 3)},
    }

    # ---- 1) 알고리즘 비교
    main_runs = {name: load("main", name) for name in ("random",) + ALGOS}
    summary["main"] = {name: describe(runs) for name, runs in main_runs.items()}
    rows = []
    for name in ("random",) + ALGOS:
        s = summary["main"][name]
        rows.append([LABEL[name]] + [fmt(s["test"][k]["exact"]) for k in ("hop1", "hop2", "hop3", "all")]
                    + [fmt(s["test"]["all"]["f1"]), fmt(s["test"]["all"]["path_acc"]),
                       fmt(s["test_new"]["all"]["exact"]), reach_text(s, with_ci=True),
                       fmt(s["train_time"], pct=False) if "train_time" in s else "–"])
    write_table("main", ["알고리즘", "1홉 EM", "2홉 EM", "3홉 EM", "전체 EM", "전체 F1", "경로 정확도",
                         "새 표현 EM", f"valid EM {THRESHOLD:.0%} 도달 에피소드", "학습 시간(초)"], rows)
    random_level = {k: summary["main"]["random"]["valid"][k]["exact"][0] for k in ("all", "hop1", "hop2", "hop3")}
    fig_learning_curves({a: main_runs[a] for a in ALGOS}, random_level)
    fig_test_by_hop(summary["main"])
    fig_generalization(summary["main"])
    summary["by_type"] = fig_by_type({a: main_runs[a] for a in ALGOS})
    summary["by_type_new"] = new_phrasing_by_type({a: main_runs[a] for a in ALGOS})
    rows = [[n.replace("_to_", " → "), v["template"]] + [f"{v[a]['exact'] * 100:.1f}" for a in ALGOS]
            for n, v in summary["by_type_new"].items()]
    write_table("by_question_type_new_phrasing",
                ["질문 유형", "새 표현 템플릿 (test_new EM, %)"] + [LABEL[a] for a in ALGOS], rows)
    summary["path_errors"] = path_errors(data)
    summary["q_example"] = q_value_example(data)
    rows = [[LABEL[a], f"{e['wrong']:,} / {e['episodes']:,} ({e['wrong'] / e['episodes']:.1%})",
             f"{e['wrong_but_exact'] / max(e['wrong'], 1):.1%}",
             f"{e['director_writer_swaps'] / max(e['wrong'], 1):.1%}",
             "; ".join(f"{t['qtype'].replace('_to_', '→')}: {t['path']} ({t['count']})" for t in e["top"][:3])]
            for a, e in summary["path_errors"].items()]
    write_table("path_errors", ["알고리즘", "경로가 정답과 다른 에피소드", "그중 답은 맞은 비율",
                                "그중 감독·작가 관계를 맞바꾼 비율", "가장 흔한 경우 (유형: 고른 경로 (횟수))"], rows)
    rows = [[n.replace("_to_", " → ")] + [f"{summary['by_type'][n][a] * 100:.1f}" for a in ALGOS]
            for n in summary["by_type"]]
    write_table("by_question_type", ["질문 유형 (test EM, %)"] + [LABEL[a] for a in ALGOS], rows)

    # ---- 2) 보상 설계 (기본 조건 f1 은 main 의 seed 1~5)
    seeds = range(1, 6)
    summary["reward"] = {a: {"f1": describe(load("main", a, seeds))}
                         | {r: describe(load("reward", f"{a}-{r}")) for r in ("exact", "hit")} for a in ALGOS}
    rows = [[LABEL[a], {"f1": "F1 (기본)", "exact": "Exact", "hit": "Hit"}[r]]
            + [fmt(summary["reward"][a][r]["test"]["all"][m]) for m in ("exact", "f1", "path_acc")]
            + [fmt(summary["reward"][a][r]["test"]["all"]["path_len"], pct=False, digits=2)]
            for a in ALGOS for r in ("f1", "exact", "hit")]
    write_table("reward_design", ["알고리즘", "학습 보상", "test EM", "test F1", "경로 정확도", "평균 경로 길이"], rows)
    fig_reward(summary["reward"])

    # ---- 3) 하이퍼파라미터 민감도
    specs = [("q_init", "q_learning", "q_init", "Initial Q-value", "1.0", {"0.0": "q_init=0"}),
             ("q_eps_decay", "q_learning", "eps_decay", "Epsilon decay fraction", "0.5",
              {"0.2": "eps_decay=0.2", "0.8": "eps_decay=0.8"}),
             ("q_alpha", "q_learning", "alpha", "Step size alpha", "0.2", {"0.05": "alpha=0.05", "0.5": "alpha=0.5"}),
             ("dqn_lr", "dqn", "lr", "Learning rate", "0.001", {"0.0003": "lr=0.0003", "0.003": "lr=0.003"}),
             ("reinforce_entropy", "reinforce", "entropy_coef", "Entropy coefficient", "0.1",
              {"0.0": "entropy_coef=0.0", "0.01": "entropy_coef=0.01", "0.05": "entropy_coef=0.05"})]
    panels, rows = [], []
    for group, algo, param, label, default, others in specs:
        values = {default: describe(load("main", algo, seeds))}
        values |= {v: describe(load(group, d)) for v, d in others.items()}
        values = dict(sorted(values.items(), key=lambda kv: float(kv[0])))
        panels.append({"group": group, "algo": algo, "param": param, "label": label, "default": default,
                       "values": values})
        for v, s in values.items():
            rows.append([LABEL[algo], param, v + (" (기본)" if v == default else ""), fmt(s["test"]["all"]["exact"]),
                         fmt(s["test"]["hop3"]["exact"]), fmt(s["test_new"]["all"]["exact"]), reach_text(s)])
    summary["hparams"] = panels
    write_table("hyperparameters", ["알고리즘", "하이퍼파라미터", "값", "test EM", "3홉 EM", "새 표현 EM",
                                    f"valid EM {THRESHOLD:.0%} 도달 에피소드 (도달 시드)"], rows)
    fig_hparams(panels)

    # ---- 4) 할인율
    summary["gamma"] = {a: {"0.9": describe(load("main", a, seeds)), "1.0": describe(load("gamma", f"{a}-gamma=1.0"))}
                        for a in ("q_learning", "dqn")}
    rows = [[LABEL[a], g + (" (기본)" if g == "0.9" else "")]
            + [fmt(summary["gamma"][a][g]["test"]["all"][m]) for m in ("exact", "path_acc")]
            + [fmt(summary["gamma"][a][g]["test"]["hop1"]["path_len"], pct=False, digits=2),
               fmt(summary["gamma"][a][g]["test"]["all"]["path_len"], pct=False, digits=2)]
            for a in ("q_learning", "dqn") for g in ("0.9", "1.0")]
    write_table("gamma", ["알고리즘", "gamma", "test EM", "경로 정확도", "1홉 질문의 평균 경로 길이", "전체 평균 경로 길이"],
                rows)

    summary["example"] = fig_path_example(data)
    extra_validation(data, summary, main_runs)
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False),
                                                   encoding="utf-8")
    for name in ("main", "reward_design", "hyperparameters", "gamma", "path_errors", "baselines", "representation",
                 "significance", "unseen_topics"):
        print(f"\n## {name}\n" + (TABLES / f"{name}.md").read_text())


if __name__ == "__main__":
    main()
