| 알고리즘 | 경로가 정답과 다른 에피소드 | 그중 답은 맞은 비율 | 그중 감독·작가 관계를 맞바꾼 비율 | 가장 흔한 경우 (유형: 고른 경로 (횟수)) |
|---|---:|---:|---:|---:|
| Q-learning | 302 / 5,040 (6.0%) | 29.5% | 35.8% | director→movie→genre: written_by^-1 > has_genre (40); director→movie→year: written_by^-1 > release_year (38); writer→movie: directed_by^-1 (30) |
| DQN | 51 / 5,040 (1.0%) | 52.9% | 68.6% | director→movie→genre: written_by^-1 > has_genre (23); writer→movie: directed_by^-1 (11); director→movie: directed_by^-1 > written_by > written_by^-1 (6) |
| REINFORCE | 120 / 5,040 (2.4%) | 34.2% | 41.7% | writer→movie: directed_by^-1 (50); movie→director→movie→actor: starred_actors > starred_actors^-1 (14); actor→movie→year: directed_by^-1 > release_year (11) |
