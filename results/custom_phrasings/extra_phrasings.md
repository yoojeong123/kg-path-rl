# 직접 쓴 질문 표현 평가: extra_phrasings

템플릿 23개, 질문 504개 (유형별 test 토픽 전부). EM(%), 평균 ± 95% 신뢰구간(시드).

| 방법 | 실행 수 | 전체 EM | 1홉 EM | 2홉 EM | 3홉 EM |
|---|---|---|---|---|---|
| Q-learning | 10 | 4.8 ± 0.0 | 12.8 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| DQN | 10 | 88.8 ± 5.5 | 92.4 ± 6.5 | 87.6 ± 7.8 | 85.3 ± 11.5 |
| REINFORCE | 10 | 86.0 ± 5.2 | 92.7 ± 7.7 | 79.0 ± 10.1 | 87.1 ± 6.3 |
| 전수 탐색 + 템플릿 매칭 | 1 | 70.0 | 77.0 | 65.5 | 66.7 |
| 경로 분류기 (지도학습) | 10 | 78.6 ± 1.6 | 91.0 ± 4.4 | 65.5 ± 0.0 | 80.5 ± 0.0 |

## 템플릿별 결과

| 유형 | 템플릿 | 모르는 단어 | Q-learning | DQN | REINFORCE | 전수 탐색 + 템플릿 매칭 | 경로 분류기 (지도학습) | DQN이 가장 자주 고른 경로 (정답 경로) |
|---|---|---|---|---|---|---|---|---|
| movie → director | tell me who directed the movie [E] | tell, me, movie | 37.5 | 100.0 | 100.0 | 100.0 | 100.0 | directed_by (directed_by) |
| movie → writer | tell me who wrote the movie [E] | tell, me, movie | 4.2 | 100.0 | 100.0 | 100.0 | 100.0 | written_by (written_by) |
| movie → actor | who acted in the movie [E] | movie | 0.0 | 100.0 | 100.0 | 100.0 | 30.0 | starred_actors (starred_actors) |
| movie → genre | what kind of genre is the movie [E] | kind, movie | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | has_genre (has_genre) |
| movie → year | in what year did the movie [E] come out | movie, come, out | 0.0 | 86.7 | 80.0 | 0.0 | 100.0 | release_year (release_year) |
| director → movie | what movies has [E] directed | has | 5.3 | 93.7 | 98.4 | 0.0 | 100.0 | directed_by^-1 (directed_by^-1) |
| writer → movie | what movies has [E] written | has | 29.2 | 98.3 | 94.2 | 100.0 | 100.0 | written_by^-1 (written_by^-1) |
| actor → movie | what movies has [E] acted in | has | 25.0 | 60.8 | 70.0 | 100.0 | 100.0 | starred_actors^-1 (starred_actors^-1) |
| director → movie → actor | which actors were in the movies that [E] directed | that | 0.0 | 90.0 | 91.6 | 0.0 | 100.0 | directed_by^-1 > starred_actors (directed_by^-1 > starred_actors) |
| director → movie → genre | what genres are the movies that [E] directed | that | 0.0 | 84.2 | 95.8 | 100.0 | 100.0 | directed_by^-1 > has_genre (directed_by^-1 > has_genre) |
| director → movie → year | in what years did the movies directed by [E] come out | come, out | 0.0 | 70.0 | 69.5 | 100.0 | 0.0 | directed_by^-1 > release_year (directed_by^-1 > release_year) |
| actor → movie → director | who were the directors of the movies that [E] acted in | that | 0.0 | 93.8 | 38.8 | 0.0 | 100.0 | starred_actors^-1 > directed_by (starred_actors^-1 > directed_by) |
| actor → movie → genre | what genres are the movies that [E] acted in | that | 0.0 | 100.0 | 80.0 | 100.0 | 100.0 | starred_actors^-1 > has_genre (starred_actors^-1 > has_genre) |
| actor → movie → year | in what years did the movies starring [E] come out | come, out | 0.0 | 60.0 | 90.0 | 100.0 | 0.0 | starred_actors^-1 > release_year (starred_actors^-1 > release_year) |
| actor → movie → actor | which actors have appeared in a movie with [E] | have, appeared, a, movie | 0.0 | 100.0 | 100.0 | 0.0 | 0.0 | starred_actors^-1 > starred_actors (starred_actors^-1 > starred_actors) |
| movie → director → movie | what else did the director of [E] direct | else | 0.0 | 100.0 | 45.3 | 100.0 | 100.0 | directed_by > directed_by^-1 (directed_by > directed_by^-1) |
| movie → actor → movie | what else did the actors of [E] star in | else | 0.0 | 90.0 | 94.2 | 100.0 | 100.0 | starred_actors > starred_actors^-1 (starred_actors > starred_actors^-1) |
| movie → director → movie → actor | who acted in the other movies made by the director of [E] | made | 0.0 | 100.0 | 85.3 | 100.0 | 100.0 | directed_by > directed_by^-1 > starred_actors (directed_by > directed_by^-1 > starred_actors) |
| movie → director → movie → genre | what genres are the other movies made by the director of [E] | made | 0.0 | 90.0 | 96.5 | 100.0 | 100.0 | directed_by > directed_by^-1 > has_genre (directed_by > directed_by^-1 > has_genre) |
| movie → director → movie → year | in what years did the other movies by the director of [E] come out | come, out | 0.0 | 60.0 | 38.8 | 0.0 | 100.0 | directed_by > directed_by^-1 > release_year (directed_by > directed_by^-1 > release_year) |
| movie → actor → movie → director | who were the directors of the other movies that the actors of [E] appeared in | that, appeared | 0.0 | 100.0 | 100.0 | 0.0 | 100.0 | starred_actors > starred_actors^-1 > directed_by (starred_actors > starred_actors^-1 > directed_by) |
| movie → actor → movie → genre | what genres are the other movies that the actors of [E] appeared in | that, appeared | 0.0 | 100.0 | 100.0 | 100.0 | 100.0 | starred_actors > starred_actors^-1 > has_genre (starred_actors > starred_actors^-1 > has_genre) |
| movie → actor → movie → year | in what years did the other movies with the actors of [E] come out | come, out | 0.0 | 60.0 | 90.0 | 100.0 | 0.0 | starred_actors > starred_actors^-1 > release_year (starred_actors > starred_actors^-1 > release_year) |
