| 질문 유형 | 새 표현 템플릿 (test_new EM, %) | Q-learning | DQN | REINFORCE |
|---|---:|---:|---:|---:|
| movie → director | which person directed the film <e> | 37.5 | 82.1 | 100.0 |
| movie → writer | which person wrote the film <e> | 4.2 | 95.4 | 100.0 |
| movie → actor | which people starred in the film <e> | 0.0 | 85.0 | 100.0 |
| movie → genre | the film <e> is of what genre | 0.0 | 100.0 | 100.0 |
| movie → year | what year was the film <e> released | 0.0 | 96.7 | 100.0 |
| director → movie | which films did <e> direct | 5.3 | 100.0 | 98.4 |
| writer → movie | which films did <e> write | 29.2 | 97.9 | 92.9 |
| actor → movie | which films did <e> star in | 25.0 | 100.0 | 100.0 |
| director → movie → actor | which actors starred in the films that <e> directed | 0.0 | 85.3 | 91.6 |
| director → movie → genre | the films that <e> directed are of what genres | 0.0 | 83.2 | 97.9 |
| director → movie → year | what years were the films that <e> directed released | 0.0 | 98.4 | 98.9 |
| actor → movie → director | which directors directed the films that <e> starred in | 0.0 | 71.7 | 57.9 |
| actor → movie → genre | the films that <e> starred in are of what genres | 0.0 | 100.0 | 80.0 |
| actor → movie → year | what years were the films that <e> starred in released | 0.0 | 98.8 | 95.0 |
| actor → movie → actor | which actors starred in the films that <e> starred in | 0.0 | 86.2 | 100.0 |
| movie → director → movie | which other films share a director with <e> | 0.0 | 64.1 | 90.6 |
| movie → actor → movie | which other films share actors with <e> | 0.0 | 100.0 | 100.0 |
| movie → director → movie → actor | which actors starred in other films that share a director with <e> | 0.0 | 0.6 | 0.0 |
| movie → director → movie → genre | other films that share a director with <e> are of what genres | 0.0 | 31.8 | 56.5 |
| movie → director → movie → year | what years were other films that share a director with <e> released | 0.0 | 75.3 | 38.8 |
| movie → actor → movie → director | which directors directed other films that share actors with <e> | 0.0 | 80.0 | 0.0 |
| movie → actor → movie → genre | other films that share actors with <e> are of what genres | 0.0 | 100.0 | 70.0 |
| movie → actor → movie → year | what years were other films that share actors with <e> released | 0.0 | 100.0 | 100.0 |
