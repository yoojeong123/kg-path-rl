# 지식그래프에서 질문에 맞는 경로를 탐색하는 강화학습 에이전트

강화학습 프로젝트 · 20201607 유정

질문이 주어지면 지식그래프(KG)의 토픽 엔티티에서 출발해 **어떤 관계를 따라가야 답에 닿는지**를 강화학습으로 배우는 에이전트입니다.
영화 148편 규모의 소규모 KG와 1~3홉 질문 3,028개를 직접 구축하고, 관계를 한 홉씩 고르는 문제를 MDP로 정의한 뒤
**Q-learning, DQN, REINFORCE**를 직접 구현해 탐색 성능을 비교했습니다. 정답 경로는 학습에 쓰지 않고, 마지막에 낸 답이 맞았는지만 보상으로 줍니다.

- 보고서: [report/report.pdf](report/report.pdf) (GitHub에서 바로 보기), [report/report.pptx](report/report.pptx)
- 학습된 모델: [checkpoints/q_learning.json](checkpoints/q_learning.json), [checkpoints/dqn.pt](checkpoints/dqn.pt), [checkpoints/reinforce.pt](checkpoints/reinforce.pt)

## 핵심 결과

테스트 504문항(학습 때 보지 못한 토픽), 시드 10개의 평균 ± 95% 신뢰구간입니다. EM은 예측한 답 집합이 정답 집합과 완전히 같은 비율(%)입니다.

| 알고리즘 | 1홉 EM | 2홉 EM | 3홉 EM | 전체 EM | 전체 F1 | 경로 정확도 | 새 표현 EM | valid EM 95% 도달 에피소드 | 학습 시간(초) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 15.0 ± 1.9 | 6.5 ± 1.4 | 2.4 ± 0.9 | 8.7 ± 0.8 | 11.0 ± 0.9 | 7.1 ± 0.9 | 8.7 ± 0.8 | – | – |
| Q-learning | 96.8 ± 0.4 | 92.3 ± 0.6 | 99.7 ± 0.3 | 95.8 ± 0.2 | 96.2 ± 0.3 | 94.0 ± 0.2 | 4.8 ± 0.0 | 10,450 ± 724 (10/10) | 2.5 ± 0.1 |
| DQN | 99.6 ± 0.4 | 99.3 ± 0.6 | 99.7 ± 0.7 | 99.5 ± 0.4 | 99.8 ± 0.2 | 99.0 ± 0.7 | 86.0 ± 3.5 | 3,250 ± 386 (10/10) | 33.5 ± 0.5 |
| REINFORCE | 99.3 ± 0.4 | 98.4 ± 0.4 | 97.3 ± 3.3 | 98.4 ± 0.8 | 98.8 ± 0.7 | 97.6 ± 0.8 | 82.6 ± 4.8 | 11,550 ± 834 (10/10) | 24.8 ± 0.6 |

- 세 알고리즘 모두 무작위 정책(8.7%)을 크게 넘습니다. DQN이 평균 정답률이 가장 높고(99.5%) 가장 빨리 배웁니다(valid EM 95% 도달까지 약 3,250 에피소드).
- 표 기반 Q-learning은 학습이 10배 이상 빠르지만(실행당 2.5초), 처음 보는 표현의 질문에는 대응하지 못합니다. 질문 단어를 입력으로 쓰는 DQN과 REINFORCE는 새 표현에서도 80%대 정답률을 유지합니다.
- 보상을 느슨하게(hit) 주면 세 알고리즘 모두 평균 정답률이 떨어집니다. Q-learning은 낙관적 초기값이 없으면, REINFORCE는 엔트로피 보너스가 없으면 3홉 정답률이 크게 떨어집니다(각각 37.2%, 64.4%). 자세한 내용은 [실험 결과](#실험-결과)에 있습니다.

![학습 곡선](results/figures/learning_curves.png)

## 실행 방법

Python 3.9 이상에서 동작합니다(3.9와 3.13에서 확인). GPU는 필요 없습니다.

```bash
git clone https://github.com/yoojeong123/kg-path-rl.git
cd kg-path-rl

# 가상환경을 만들어 그 안에 설치합니다. 가상환경을 켠 터미널에서는 pip, python, pytest가 모두 이 환경의 것으로 실행됩니다.
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1) 테스트: 환경 규칙, 데이터, 갱신식을 검증합니다 (33개, 약 15초)
pytest -q

# 2) 학습된 모델로 질문에 답해 보기 (토픽 엔티티는 [대괄호]로 표시)
python scripts/demo.py --algo dqn "who directed the movies starring [Susan Sarandon]"

# 3) 에이전트 하나 학습 (Q-learning 약 3초, DQN·REINFORCE 약 30초)
python scripts/train.py --algo q_learning --seed 0 --out results/demo/q_learning
python scripts/train.py --algo dqn --seed 0 --out results/demo/dqn
python scripts/train.py --algo reinforce --reward exact --set entropy_coef=0.05

# 4) 보고서의 모든 실험 재현 (학습 120회 + 무작위 정책 평가 10회, 2코어에서 약 19분) 후 표·그림 생성
python scripts/run_experiments.py
python scripts/analyze.py
```

Windows에서는 `python3` 대신 `python`, `source .venv/bin/activate` 대신 `.venv\Scripts\activate` 를 씁니다. 가상환경 없이 `pip3`로 설치했다면 `pytest`는 `python3 -m pytest`로, `python`은 `python3`로 바꿔 실행합니다.

데모 출력 예시:

```text
Q: who directed the movies starring [Susan Sarandon]
  1단계  행동: starred_actors^-1   현재 위치(3): Atlantic City, The Great Waldo Pepper, The Witches of Eastwick
  2단계  행동: directed_by         현재 위치(3): George Miller, George Roy Hill, Louis Malle
  3단계  행동: STOP                현재 위치(3): George Miller, George Roy Hill, Louis Malle
  답: George Miller, George Roy Hill, Louis Malle
```

데이터를 처음부터 다시 만들려면 `python scripts/build_kg.py` (원본 kb.txt를 내려받아 KG 추출) 다음에 `python scripts/make_questions.py` 를 실행합니다. 두 스크립트 모두 결정적이어서 저장소에 들어 있는 `data/` 와 같은 파일이 만들어집니다.

## 문제 정의 (MDP)

에피소드 하나가 질문 하나입니다. 에이전트는 토픽 엔티티에서 출발해 따라갈 관계를 한 홉씩 고르고, STOP으로 현재 위치의 엔티티들을 답으로 제출합니다.

| 요소 | 정의 |
|---|---|
| 상태 | 질문 문장, 지금까지 고른 관계 이력, 현재 위치에서 갈 수 있는 관계(행동 마스크). 정답 집합·정답 경로·홉 수는 주어지지 않음 |
| 행동 | 11개 = 방향 관계 10개(관계 5종 × 정방향·역방향) + STOP |
| 전이 | 결정적. 현재 엔티티 집합 전체를 고른 관계로 한 홉 이동하고, 토픽 엔티티는 결과에서 제외 |
| 종료 | STOP 선택, 3홉 이동, 더 갈 곳이 없음(집합이 빔) 중 하나 |
| 보상 | 종료 시점에 한 번. 제출한 집합과 정답 집합의 F1 (비교 실험: exact, hit). 중간 단계는 0, 할인율 γ = 0.9 |

예: `who directed the movies starring [Susan Sarandon]` → `starred_actors^-1` → `directed_by` → `STOP`

![탐색 예시](results/figures/path_example.png)

관측은 Gymnasium `Dict` 공간입니다: `template`(학습용 템플릿 번호, 표 기반 에이전트용), `bow`(질문 bag-of-words, 신경망용), `history`, `step`, `action_mask`. 구현은 [kgpath/env.py](kgpath/env.py)에 있습니다.

## 데이터

**소규모 지식그래프** ([data/kg_triples.tsv](data/kg_triples.tsv), 생성: [scripts/build_kg.py](scripts/build_kg.py))

- 원본: MetaQA 데이터셋의 영화 지식베이스 `kb.txt` (WikiMovies 기반, 영화 약 1.6만 편)
- 관계 5종만 사용: `directed_by`, `written_by`, `starred_actors`, `has_genre`, `release_year`
- 후보 영화: 감독·작가 1명 이상, 배우 2명 이상, 장르 1개 이상, 개봉 연도가 정확히 1개
- 참여 편수 상위 55명(허브 인물) 중 2명 이상이 참여한 영화만 선택 → 서로 촘촘히 연결된 148편

| | 수 |
|---|---:|
| 엔티티 | 762 (영화 148, 인물 531, 장르 17, 개봉 연도 66) |
| 트리플 | 1,241 (directed_by 159, written_by 262, starred_actors 477, has_genre 195, release_year 148) |

**질문** (`data/questions_*.jsonl`, 생성: [scripts/make_questions.py](scripts/make_questions.py), 유형 정의: [kgpath/questions.py](kgpath/questions.py))

- 질문 유형 23종(1홉 8, 2홉 9, 3홉 6). 유형 하나는 정답 관계 경로 1개와 영어 문장 템플릿 4개로 이루어집니다.
- 정답은 경로를 KG에서 실행해 얻으므로 라벨 잡음이 없습니다.
- (유형, 토픽) 쌍을 train/valid/test = 70/10/20으로 나눠, test의 조합은 학습 때 본 적이 없습니다.
- 유형별 템플릿 4개 중 3개만 학습에 쓰고, 나머지 1개는 `test_new`(test와 같은 질문을 처음 보는 표현으로 물음)에만 씁니다.

| 분할 | 1홉 | 2홉 | 3홉 | 합계 |
|---|---:|---:|---:|---:|
| train | 654 | 679 | 435 | 1,768 |
| valid | 93 | 96 | 63 | 252 |
| test | 187 | 194 | 123 | 504 |
| test_new | 187 | 194 | 123 | 504 |

테스트 질문 하나에서 에이전트가 낼 수 있는 경로는 평균 24.4개(1홉 25.0, 2홉 17.5, 3홉 34.2)이고, 그중 정답 경로는 하나입니다.

## 알고리즘과 하이퍼파라미터

세 알고리즘 모두 외부 RL 라이브러리 없이 NumPy·PyTorch로 직접 구현했고, 고를 수 없는 행동은 마스크로 제외합니다.

| 알고리즘 | 상태 표현 | 핵심 | 기본 하이퍼파라미터 |
|---|---|---|---|
| Q-learning ([코드](kgpath/agents/q_learning.py)) | (템플릿 번호, 관계 이력)의 표 | off-policy TD, ε-greedy, 낙관적 초기값 | α 0.2, ε 1.0→0.05(학습의 앞 50% 동안 선형 감소), 초기 Q값 1.0 |
| DQN ([코드](kgpath/agents/dqn.py)) | 질문 bag-of-words + 이력 + 단계 + 마스크 (97차원) | MLP 64-64, 경험 재현, 타깃 네트워크, Huber 손실 | 학습률 1e-3, 버퍼 20,000, 배치 64, 2스텝마다 갱신, 타깃 동기화 250회마다, ε 1.0→0.05 |
| REINFORCE ([코드](kgpath/agents/reinforce.py)) | DQN과 같은 입력 | 정책 MLP 64-64, 이동 평균 기준선, 엔트로피 보너스 | 학습률 1e-3, 엔트로피 계수 0.1, 16 에피소드마다 갱신, 기준선 감쇠 0.95 |

공통: 할인율 γ = 0.9, 실행당 20,000 에피소드, 최대 3홉. Q-learning의 초기 Q값과 ε 스케줄, REINFORCE의 엔트로피 계수·학습률·갱신 주기는 seed 0의 예비 실험에서 valid 정답률을 보고 정했고, DQN과 나머지 값은 처음 정한 값을 그대로 썼습니다. 아래 실험에는 seed 0을 쓰지 않았습니다.

## 실험 결과

- 절차: 실행당 20,000 에피소드를 학습하면서 500 에피소드마다 valid(252문항)를 평가하고, 학습이 끝난 최종 정책을 test(504문항)와 test_new(504문항)에서 평가했습니다.
- 반복: 알고리즘 비교는 시드 10개(1~10), 나머지 비교 실험은 시드 5개(1~5). 모든 수치는 평균 ± 95% 신뢰구간(t-분포)입니다.
- 지표: EM(답 집합 완전 일치), F1, 경로 정확도(고른 경로 = 정답 경로), 평균 경로 길이, valid EM 95% 도달 에피소드.
- 환경: Linux, CPU 2코어(GPU 미사용), Python 3.13, PyTorch 2.15, Gymnasium 1.4.
- 원자료는 `results/runs/`, 표는 `results/tables/`, 그림은 `results/figures/`, 전체 요약은 `results/summary.json` 에 있습니다.

### 1) 알고리즘 비교

핵심 결과의 표와 같습니다. 홉 수별 테스트 정답률과, 학습 때 본 표현(seen)·처음 보는 표현(new)에서의 정답률입니다.

![홉별 테스트 정답률](results/figures/test_by_hop.png)
![새 표현 일반화](results/figures/generalization.png)

### 2) 보상 설계

| 알고리즘 | 학습 보상 | test EM | test F1 | 경로 정확도 | 평균 경로 길이 |
|---|---:|---:|---:|---:|---:|
| Q-learning | F1 (기본) | 95.7 ± 0.4 | 96.2 ± 0.6 | 94.0 ± 0.2 | 1.91 ± 0.01 |
| Q-learning | Exact | 95.8 ± 0.4 | 96.2 ± 0.5 | 94.1 ± 0.3 | 1.91 ± 0.00 |
| Q-learning | Hit | 93.5 ± 0.5 | 94.8 ± 0.3 | 90.3 ± 0.5 | 1.91 ± 0.00 |
| DQN | F1 (기본) | 99.6 ± 0.8 | 99.8 ± 0.4 | 99.3 ± 1.1 | 1.87 ± 0.00 |
| DQN | Exact | 99.6 ± 0.3 | 99.8 ± 0.2 | 98.9 ± 1.5 | 1.88 ± 0.02 |
| DQN | Hit | 94.6 ± 4.7 | 96.2 ± 3.4 | 93.7 ± 4.8 | 1.87 ± 0.06 |
| REINFORCE | F1 (기본) | 98.1 ± 1.9 | 98.5 ± 1.8 | 97.3 ± 1.9 | 1.87 ± 0.02 |
| REINFORCE | Exact | 99.2 ± 0.3 | 99.5 ± 0.2 | 98.4 ± 0.3 | 1.87 ± 0.00 |
| REINFORCE | Hit | 76.7 ± 3.6 | 82.4 ± 3.4 | 75.2 ± 3.1 | 1.86 ± 0.06 |

정답과 하나라도 겹치면 1을 주는 hit 보상에서는 세 알고리즘 모두 평균 정답률이 떨어집니다(REINFORCE는 76.7%까지). 정답과 일부만 겹치는 틀린 경로도 만점을 받아 정답 경로와 구분되지 않기 때문입니다. F1과 exact 사이에는 신뢰구간을 넘는 차이가 없었습니다.

![보상 설계](results/figures/reward_design.png)

### 3) 하이퍼파라미터 민감도

| 알고리즘 | 하이퍼파라미터 | 값 | test EM | 3홉 EM | 새 표현 EM | valid EM 95% 도달 에피소드 (도달 시드) |
|---|---:|---:|---:|---:|---:|---:|
| Q-learning | q_init | 0.0 | 81.1 ± 1.8 | 37.2 ± 7.8 | 4.8 ± 0.0 | 미도달 (0/5) |
| Q-learning | q_init | 1.0 (기본) | 95.7 ± 0.4 | 99.7 ± 0.6 | 4.8 ± 0.0 | 10,600 (5/5) |
| Q-learning | eps_decay | 0.2 | 95.9 ± 0.6 | 99.5 ± 0.6 | 4.8 ± 0.0 | 8,600 (5/5) |
| Q-learning | eps_decay | 0.5 (기본) | 95.7 ± 0.4 | 99.7 ± 0.6 | 4.8 ± 0.0 | 10,600 (5/5) |
| Q-learning | eps_decay | 0.8 | 95.4 ± 0.6 | 98.7 ± 0.9 | 4.8 ± 0.0 | 12,700 (5/5) |
| Q-learning | alpha | 0.05 | 87.1 ± 1.5 | 79.7 ± 11.4 | 4.8 ± 0.0 | 미도달 (0/5) |
| Q-learning | alpha | 0.2 (기본) | 95.7 ± 0.4 | 99.7 ± 0.6 | 4.8 ± 0.0 | 10,600 (5/5) |
| Q-learning | alpha | 0.5 | 96.5 ± 0.4 | 99.7 ± 0.6 | 4.8 ± 0.0 | 9,900 (5/5) |
| DQN | lr | 0.0003 | 99.7 ± 0.4 | 99.7 ± 0.9 | 91.4 ± 4.4 | 4,000 (5/5) |
| DQN | lr | 0.001 (기본) | 99.6 ± 0.8 | 99.3 ± 1.8 | 84.8 ± 6.9 | 3,300 (5/5) |
| DQN | lr | 0.003 | 99.5 ± 0.5 | 99.3 ± 1.3 | 71.7 ± 14.8 | 3,500 (5/5) |
| REINFORCE | entropy_coef | 0.0 | 86.0 ± 16.5 | 64.4 ± 45.1 | 72.0 ± 13.8 | 16,000 (1/5) |
| REINFORCE | entropy_coef | 0.01 | 89.5 ± 6.0 | 78.0 ± 15.2 | 75.3 ± 8.6 | 미도달 (0/5) |
| REINFORCE | entropy_coef | 0.05 | 97.6 ± 1.9 | 93.8 ± 7.4 | 82.5 ± 8.1 | 12,800 (5/5) |
| REINFORCE | entropy_coef | 0.1 (기본) | 98.1 ± 1.9 | 95.8 ± 7.9 | 82.1 ± 7.4 | 10,900 (5/5) |

- Q-learning은 초기 Q값을 0으로 두면 3홉 정답률이 37.2%에 그칩니다. 낙관적 초기값(1.0)이 안 가 본 경로를 체계적으로 시도하게 만듭니다.
- REINFORCE는 엔트로피 계수가 0이나 0.01이면 대부분의 시드가 valid 95%에 도달하지 못합니다(탐색이 부족해 정책이 일찍 굳는 것으로 보입니다).
- DQN의 테스트 정답률은 학습률에 둔감하지만, 새 표현 정답률은 학습률이 클수록 낮아지는 경향을 보였습니다.

![하이퍼파라미터](results/figures/hyperparameters.png)

### 4) 할인율

| 알고리즘 | gamma | test EM | 경로 정확도 | 1홉 질문의 평균 경로 길이 | 전체 평균 경로 길이 |
|---|---:|---:|---:|---:|---:|
| Q-learning | 0.9 (기본) | 95.7 ± 0.4 | 94.0 ± 0.2 | 1.05 ± 0.01 | 1.91 ± 0.01 |
| Q-learning | 1.0 | 97.5 ± 0.1 | 97.4 ± 0.0 | 1.07 ± 0.01 | 1.91 ± 0.00 |
| DQN | 0.9 (기본) | 99.6 ± 0.8 | 99.3 ± 1.1 | 1.00 ± 0.00 | 1.87 ± 0.00 |
| DQN | 1.0 | 99.2 ± 0.2 | 98.0 ± 0.8 | 1.06 ± 0.07 | 1.89 ± 0.03 |

Q-learning은 γ = 1.0에서 오히려 정답률이 높았습니다. γ = 0.9에서는 정답 행동의 참값(예: 0.81)이 낙관적 초기값(1.0)보다 낮아, 드물게만 유효해서 덜 갱신된 행동의 값이 정답 행동보다 높게 남기 때문으로 보입니다. DQN은 γ = 1.0에서 1홉 질문의 평균 경로 길이가 1.00에서 1.06으로 늘고 경로 정확도 평균이 조금 낮아졌습니다.

### 5) 질문 유형별 정답률과 경로 오류

| 알고리즘 | 경로가 정답과 다른 에피소드 | 그중 답은 맞은 비율 | 그중 감독·작가 관계를 맞바꾼 비율 | 가장 흔한 경우 (유형: 고른 경로 (횟수)) |
|---|---:|---:|---:|---:|
| Q-learning | 302 / 5,040 (6.0%) | 29.5% | 35.8% | director→movie→genre: written_by^-1 > has_genre (40); director→movie→year: written_by^-1 > release_year (38); writer→movie: directed_by^-1 (30) |
| DQN | 51 / 5,040 (1.0%) | 52.9% | 68.6% | director→movie→genre: written_by^-1 > has_genre (23); writer→movie: directed_by^-1 (11); director→movie: directed_by^-1 > written_by > written_by^-1 (6) |
| REINFORCE | 120 / 5,040 (2.4%) | 34.2% | 41.7% | writer→movie: directed_by^-1 (50); movie→director→movie→actor: starred_actors > starred_actors^-1 (14); actor→movie→year: directed_by^-1 > release_year (11) |

가장 흔한 오류는 감독 관계와 작가 관계를 맞바꾼 경로입니다(경로 오류의 36~69%). 이 KG에서는 영화 148편 중 31편에서 감독이 각본도 써서, 두 경로가 같은 답을 내는 경우가 많습니다. 유형별 정답률 전체는 [results/tables/by_question_type.md](results/tables/by_question_type.md)에 있습니다.

![유형별 정답률](results/figures/by_question_type.png)

## 저장소 구조

```text
kgpath/                  패키지
  kg.py                  지식그래프 (트리플 로딩, 한 홉 이동)
  questions.py           질문 유형·템플릿 정의, 질문 인코딩(템플릿 번호, bag-of-words)
  env.py                 KGPathEnv: MDP를 구현한 Gymnasium 환경
  agents/                q_learning.py, dqn.py, reinforce.py, common.py(공통 인터페이스·입력 벡터)
  train.py               학습 루프 (한 번의 실행)
  evaluate.py            평가 지표
  dataset.py             data/ 로딩
scripts/
  build_kg.py            소규모 KG 추출
  make_questions.py      질문 생성
  train.py               에이전트 하나 학습
  run_experiments.py     보고서의 모든 실험 실행
  analyze.py             표·그림·요약 생성
  demo.py                학습된 모델로 질문에 답하기
tests/                   단위 테스트 33개 (환경 규칙, 데이터, 알고리즘)
data/                    kg_triples.tsv, questions_{train,valid,test,test_new}.jsonl
checkpoints/             학습된 모델 (알고리즘 비교 실험의 seed 1)
results/                 runs/(실행별 원자료), tables/, figures/, summary.json
report/                  보고서 (pptx, pdf)
```

코드를 처음 읽을 때는 `kgpath/env.py`(문제 정의) → `kgpath/agents/q_learning.py`(가장 짧은 에이전트) → `kgpath/train.py`(학습 루프) → `tests/`(각 규칙이 어떻게 검증되는지) 순서를 권합니다.

## 한계

- 질문이 템플릿으로 생성되어 표현이 단순하고, 새 표현 평가도 유형당 템플릿 1개뿐입니다.
- 행동이 관계 단위라서 "1990년 이후 영화만"처럼 엔티티를 골라내야 하는 질문은 다루지 못합니다.
- 표 기반 Q-learning은 학습 중 유효했던 적이 드문 행동의 값이 초기값 근처에 남아, 테스트에서 잘못 선택되는 경우가 있습니다.

## 데이터 출처와 참고 자료

- KG 원본: MetaQA 데이터셋의 `kb.txt` (CC BY 3.0). Zhang et al., "Variational Reasoning for Question Answering with Knowledge Graph", AAAI 2018. https://github.com/yuyuz/MetaQA
  MetaQA의 지식베이스는 WikiMovies(Miller et al., EMNLP 2016)에서 왔습니다. 이 저장소의 `data/kg_triples.tsv` 는 그 일부를 추출한 것입니다.
- 관계 경로 탐색을 강화학습으로 푸는 접근: Das et al., "Go for a Walk and Arrive at the Answer" (MINERVA), ICLR 2018.
- Sutton & Barto, *Reinforcement Learning: An Introduction* (Q-learning, 낙관적 초기값, REINFORCE). Mnih et al., "Human-level control through deep reinforcement learning", Nature 2015 (DQN).
