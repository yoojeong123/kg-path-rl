| 비교 (앞 − 뒤) | 지표 | 시드 수 | 평균 차이(%p) | t | p (양측) |
|---|---:|---:|---:|---:|---:|
| DQN − REINFORCE | test EM | 10 / 10 | +1.1 | 2.82 | 0.014 |
| DQN − REINFORCE | 새 표현 EM | 10 / 10 | +3.4 | 1.31 | 0.210 |
| DQN − Q-learning | test EM | 10 / 10 | +3.7 | 18.64 | < 0.001 |
| DQN(템플릿 one-hot) − Q-learning | test EM | 10 / 10 | +3.9 | 25.24 | < 0.001 |
| DQN(템플릿 one-hot) − DQN(bag-of-words) | test EM | 10 / 10 | +0.1 | 0.56 | 0.581 |
| DQN − 경로 분류기 | 새 표현 EM | 10 / 10 | +11.4 | 5.76 | < 0.001 |
| Q-learning: F1 보상 − Exact 보상 | test EM | 5 / 5 | -0.0 | -0.19 | 0.855 |
| DQN: F1 보상 − Exact 보상 | test EM | 5 / 5 | +0.0 | 0.00 | 1.000 |
| REINFORCE: F1 보상 − Exact 보상 | test EM | 5 / 5 | -1.1 | -1.55 | 0.193 |
| DQN 학습률 0.0003 − 0.003 | 새 표현 EM | 5 / 5 | +19.7 | 3.53 | 0.019 |
