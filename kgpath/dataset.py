"""data/ 디렉터리의 KG와 질문 파일을 한꺼번에 불러온다."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .env import KGPathEnv
from .kg import KnowledgeGraph
from .questions import Question, QuestionEncoder, load_questions

SPLITS = ("train", "valid", "test", "test_new")
DEFAULT_DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Dataset:
    kg: KnowledgeGraph
    encoder: QuestionEncoder                 # 템플릿 번호와 어휘는 train 질문으로만 만든다
    questions: dict[str, list[Question]]

    def make_env(self, split: str, **kwargs) -> KGPathEnv:
        return KGPathEnv(self.kg, self.questions[split], self.encoder, **kwargs)


def load_dataset(data_dir: Path = DEFAULT_DATA_DIR) -> Dataset:
    data_dir = Path(data_dir)
    questions = {s: load_questions(data_dir / f"questions_{s}.jsonl") for s in SPLITS}
    return Dataset(KnowledgeGraph.load(data_dir / "kg_triples.tsv"), QuestionEncoder(questions["train"]), questions)
