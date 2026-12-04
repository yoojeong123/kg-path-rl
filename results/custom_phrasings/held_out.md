# 직접 쓴 질문 표현 평가: held_out

템플릿 23개, 질문 504개 (유형별 test 토픽 전부). EM(%), 평균 ± 95% 신뢰구간(시드).

| 방법 | 실행 수 | 전체 EM | 1홉 EM | 2홉 EM | 3홉 EM |
|---|---|---|---|---|---|
| Q-learning | 10 | 4.8 ± 0.0 | 12.8 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| DQN | 10 | 86.0 ± 3.5 | 94.5 ± 4.7 | 88.2 ± 4.4 | 69.5 ± 9.8 |
| REINFORCE | 10 | 82.6 ± 4.8 | 98.9 ± 0.4 | 89.7 ± 6.3 | 46.3 ± 14.6 |
| 전수 탐색 + 템플릿 매칭 | 1 | 57.5 | 87.2 | 44.3 | 33.3 |
| 경로 분류기 (지도학습) | 10 | 74.6 ± 2.8 | 91.0 ± 4.4 | 60.9 ± 3.0 | 71.2 ± 7.1 |

## 템플릿별 결과

| 유형 | 템플릿 | 모르는 단어 | Q-learning | DQN | REINFORCE | 전수 탐색 + 템플릿 매칭 | 경로 분류기 (지도학습) | DQN이 가장 자주 고른 경로 (정답 경로) |
|---|---|---|---|---|---|---|---|---|
| movie → director | which person directed the film [E] | person, film | 37.5 | 82.1 | 100.0 | 0.0 | 30.0 | directed_by (directed_by) |
| movie → writer | which person wrote the film [E] | person, film | 4.2 | 95.4 | 100.0 | 100.0 | 100.0 | written_by (written_by) |
| movie → actor | which people starred in the film [E] | people, film | 0.0 | 85.0 | 100.0 | 100.0 | 100.0 | starred_actors (starred_actors) |
| movie → genre | the film [E] is of what genre | film | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | has_genre (has_genre) |
| movie → year | what year was the film [E] released | film | 0.0 | 96.7 | 100.0 | 100.0 | 100.0 | release_year (release_year) |
| director → movie | which films did [E] direct | 없음 | 5.3 | 100.0 | 98.4 | 100.0 | 100.0 | directed_by^-1 (directed_by^-1) |
| writer → movie | which films did [E] write | 없음 | 29.2 | 97.9 | 92.9 | 100.0 | 100.0 | written_by^-1 (written_by^-1) |
| actor → movie | which films did [E] star in | 없음 | 25.0 | 100.0 | 100.0 | 100.0 | 100.0 | starred_actors^-1 (starred_actors^-1) |
| director → movie → actor | which actors starred in the films that [E] directed | that | 0.0 | 85.3 | 91.6 | 100.0 | 100.0 | directed_by^-1 > starred_actors (directed_by^-1 > starred_actors) |
| director → movie → genre | the films that [E] directed are of what genres | that | 0.0 | 83.2 | 97.9 | 100.0 | 100.0 | directed_by^-1 > has_genre (directed_by^-1 > has_genre) |
| director → movie → year | what years were the films that [E] directed released | that | 0.0 | 98.4 | 98.9 | 0.0 | 80.0 | directed_by^-1 > release_year (directed_by^-1 > release_year) |
| actor → movie → director | which directors directed the films that [E] starred in | that | 0.0 | 71.7 | 57.9 | 0.0 | 0.0 | starred_actors^-1 > directed_by (starred_actors^-1 > directed_by) |
| actor → movie → genre | the films that [E] starred in are of what genres | that | 0.0 | 100.0 | 80.0 | 100.0 | 0.0 | starred_actors^-1 > has_genre (starred_actors^-1 > has_genre) |
| actor → movie → year | what years were the films that [E] starred in released | that | 0.0 | 98.8 | 95.0 | 100.0 | 100.0 | starred_actors^-1 > release_year (starred_actors^-1 > release_year) |
| actor → movie → actor | which actors starred in the films that [E] starred in | that | 0.0 | 86.2 | 100.0 | 0.0 | 0.0 | starred_actors^-1 > starred_actors (starred_actors^-1 > starred_actors) |
| movie → director → movie | which other films share a director with [E] | share, a | 0.0 | 64.1 | 90.6 | 0.0 | 100.0 | directed_by > directed_by^-1 (directed_by > directed_by^-1) |
| movie → actor → movie | which other films share actors with [E] | share | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 | starred_actors > starred_actors^-1 (starred_actors > starred_actors^-1) |
| movie → director → movie → actor | which actors starred in other films that share a director with [E] | that, share, a | 0.0 | 0.6 | 0.0 | 100.0 | 0.0 | starred_actors > starred_actors^-1 (directed_by > directed_by^-1 > starred_actors) |
| movie → director → movie → genre | other films that share a director with [E] are of what genres | that, share, a | 0.0 | 31.8 | 56.5 | 0.0 | 71.8 | starred_actors > starred_actors^-1 > has_genre (directed_by > directed_by^-1 > has_genre) |
| movie → director → movie → year | what years were other films that share a director with [E] released | that, share, a | 0.0 | 75.3 | 38.8 | 0.0 | 20.0 | directed_by > directed_by^-1 > release_year (directed_by > directed_by^-1 > release_year) |
| movie → actor → movie → director | which directors directed other films that share actors with [E] | that, share | 0.0 | 80.0 | 0.0 | 0.0 | 100.0 | starred_actors > starred_actors^-1 > directed_by (starred_actors > starred_actors^-1 > directed_by) |
| movie → actor → movie → genre | other films that share actors with [E] are of what genres | that, share | 0.0 | 100.0 | 70.0 | 0.0 | 100.0 | starred_actors > starred_actors^-1 > has_genre (starred_actors > starred_actors^-1 > has_genre) |
| movie → actor → movie → year | what years were other films that share actors with [E] released | that, share | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | starred_actors > starred_actors^-1 > release_year (starred_actors > starred_actors^-1 > release_year) |
