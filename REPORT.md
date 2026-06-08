# Anime Recommender: project report

## Коротко

Цель проекта собрать понятный recommender pipeline: взять реальные данные, аккуратно
подготовить каталог, обучить несколько сильных библиотечных retrieval-моделей,
сравнить их между собой и собрать финальный reranker.

Итоговый MVP:

- очищенный каталог из `4,970` anime;
- `151,651` пользователей;
- `13.4M` train interactions;
- candidate generation: ALS, EASE, MultiVAE, BERT4Rec, external
  AnimeRecBERT-Hybrid, content/description embeddings, popularity;
- финальный reranker: CatBoost YetiRank;
- semantic block по описаниям тайтлов через `sentence-transformers`;
- GPT request mode: intent planning, GPT candidate generation и GPT reranking
  поверх локального candidate pool;
- FastAPI + Streamlit demo, где можно выбрать anime, поставить оценки и
  переключать разные ranking signals или писать natural-language запрос прямо
  на фронте.

Главный результат: финальный CatBoost-ranker даёт `NDCG@10 = 0.5179`,
`NDCG@20 = 0.5272`, `HitRate@10 = 0.7778` на отложенном final holdout.

## Как проект развивался

### 1. Проблема старого датасета

Первая версия данных была недостаточно удобной для хорошего финального
пайплайна. В каталоге было много нерелевантного шума: specials, recaps, PV,
короткие OVA и редкие тайтлы с малым количеством оценок. Для демо это особенно
заметно: пользователь выбирает условный `Overlord`, а recommender может
подмешивать не основные сезоны, а побочные специальные выпуски.

Для recommender system качество каталога важно почти так же, как качество модели. Если модель учится на большом количестве
редких или служебных тайтлов, она тратит capacity на объекты, которые плохо
подходят для пользовательской выдачи.

Решение:

- перейти на более подходящий современный источник:
  `MRamazan/User-Animelist-Dataset`;
- сузить каталог до более стабильной части;
- удалить явно шумные типы и слабый long tail;
- оставить достаточно большой, но управляемый каталог.

Получился двойной выигрыш: обучение стало быстрее, а рекомендации стали ближе к
тому, что пользователь ожидает видеть в anime feed.

### 2. От метрик к управляемому demo

После стабилизации CatBoost-pipeline стало понятно, что offline-метрика отвечает
только на один вариант вопроса: "какие тайтлы похожи на будущие held-out
interactions?". Для интерактивного продукта этого мало. Пользователь может
хотеть не просто "ещё похожее по совместным просмотрам", а более конкретную
инструкцию:

- мрачное и психологическое;
- похожее по описанию, но без школьной романтики;
- продолжения и близкие франшизы;
- mainstream для новичка;
- уютное slice-of-life после конкретных тайтлов.

Поэтому в MVP появился второй режим: GPT request. Локальные модели всё ещё
строят основу candidate pool, но GPT интерпретирует запрос, выбирает полезные
семейства сигналов, предлагает дополнительные catalog-matched candidates и
пишет объяснения к финальной выдаче. Это сделало demo более живым, но не
заменило offline-evaluated recommender.

## Данные и split

После фильтрации:

| Part | Rows | Users | Items |
| --- | ---: | ---: | ---: |
| Train | 13,415,653 | 151,651 | 4,970 |
| Test | 758,255 | 151,651 | 4,531 |

Для обучения и оценки CatBoost-ranker использовался отдельный ranker split.
Candidate models обучались на train data, затем test data делился на две части:

- `ranker_holdout`: обучение CatBoost на кандидатах от уже замороженных
  retrieval-моделей;
- `final_holdout`: финальная оценка reranked feed.

В ranker ablation использовался sample из `6,000` пользователей:

| Part | Rows | Users | Items |
| --- | ---: | ---: | ---: |
| Sampled test | 30,000 | 6,000 | 2,625 |
| Ranker holdout | 12,000 | 6,000 | 1,922 |
| Final holdout | 18,000 | 6,000 | 2,240 |

Такой split нужен, чтобы CatBoost не обучался на тех же positives, по которым
потом считается финальная метрика. Это не идеальная online simulation, потому
что в данных нет полноценного пользовательского временного сценария, но это
лучше, чем мерить reranker на собственном train.

## Модели и роли сигналов

Проект устроен как two-stage / hybrid recommender:

```text
user ratings / known user history
        |
        v
candidate retrieval: ALS, EASE, neural, content, popularity, text signals
        |
        v
CatBoost reranking: retrieval scores + metadata + profile/cross features
        |
        v
optional GPT layer: intent-aware candidate generation/reranking
```

Это важнее, чем список моделей сам по себе. Retrieval-источники не обязаны быть
идеальными финальными ранкерами. Их задача — принести в candidate pool разные
типы полезных кандидатов и дать CatBoost признаки. CatBoost уже учится, каким
сигналам доверять в финальном порядке. GPT включается только там, где есть
natural-language intent.

### Candidate retrieval layer

| Source / model | Роль в pipeline | Какой сигнал даёт | Результат и решение |
| --- | --- | --- | --- |
| `Popular` | Baseline, fallback и safety prior | Глобальная популярность и устойчивые mainstream titles | Полезен как sanity check и для request-only/beginner сценариев. Не главный, потому что почти не персонализируется. |
| `ALS` | Candidate source и ranker feature | Latent collaborative taste: близость пользователя и item в факторизованном пространстве | Хорошо работает на небольшом явном профиле и часто даёт адекватные taste-neighborhood кандидаты. Оставлен как core signal, но не главный, потому что EASE и CatBoost сильнее по итоговым метрикам. |
| `EASE` | Candidate source и ranker feature | Item-item collaborative / co-watch структура | Самый сильный single offline signal. Особенно хорош для франшиз, продолжений и тайтлов, которые аудитория смотрит вместе. Оставлен как ключевой retrieval source, но CatBoost остаётся дефолтом, потому что комбинирует EASE с другими признаками. |
| `Content embeddings` | Candidate source и ranker feature | Похожесть по metadata/content representation | Даёт дополнительный контентный слой и помогает расширять candidate pool. Самостоятельно слабее collaborative моделей, поэтому оставлен как auxiliary signal. |
| `Description embeddings` | Candidate source, ranker feature и GPT evidence | Семантическая похожесть описаний: сюжет, настроение, сеттинг, ограничения | Не бьёт collaborative модели по offline NDCG, но важен для natural-language запросов. Оставлен, потому что закрывает другой продуктовый сигнал. |
| `AnimeRecBERT-Hybrid` | External candidate signal, frontend ranking mode, GPT evidence | Внешний genre-aware BERT, обученный на большем anime-list dataset | На short anonymous profile оказался намного сильнее нашего BERT4Rec, но не улучшил CatBoost NDCG как дополнительная фича. Оставлен как inspectable signal и evidence для GPT, не сделан дефолтом. |
| `MultiVAE` | Neural collaborative candidate source и ranker feature | Нелинейные user-item паттерны в матрице взаимодействий | Дал полезный, но не главный сигнал. Оставлен как neural baseline/experiment и источник diversity, без заявления, что нейросеть обязана побеждать EASE. |
| `BERT4Rec` | Neural sequential/masked-list candidate source и ranker feature | Паттерны совместных списков через self-attention / masked item prediction | В known-user протоколе сравним с MultiVAE, но на коротком anonymous профиле слабый. Оставлен как обученный neural baseline и documented experiment, не как магическое улучшение. |

Такой набор не был попыткой "накидать побольше моделей". Он закрывает разные
семейства сигналов: item-item co-watch, latent taste, nonlinear collaborative
patterns, sequence/list modeling, metadata/content similarity, description
semantics и popularity prior.

### CatBoost reranking layer

Финальный локальный reranker — `CatBoost YetiRank`. Он получает:

- scores retrieval-моделей;
- user aggregates;
- item metadata;
- user-item cross features;
- taxonomy/genre features;
- compact semantic text features.

CatBoost выбран не потому, что это самый сложный вариант, а потому что он хорошо
подходит для tabular reranking: умеет смешивать неоднородные сигналы, устойчиво
работает на engineered features и легко объясняется через feature importance.
Итоговый default в сервисе — CatBoost, потому что он даёт лучший общий ranking,
а отдельные модели оставлены в UI для диагностики и сравнения поведения.

### GPT layer

GPT-слой работает отдельно от классического `/recommend` и остаётся
catalog-constrained частью пайплайна:

1. intent planner читает natural-language request и выбирает seed strategy;
2. local pipeline собирает candidate pool из локальных retrieval sources;
3. отдельный GPT-candidater может предложить дополнительные названия anime по
   смыслу запроса;
4. предложенные названия матчятся обратно в обученный каталог;
5. GPT-reranker получает только catalog-validated candidates, metadata и
   `signal_ranks`;
6. финальный ответ содержит выбранные тайтлы и короткие объяснения.

Это ограничение принципиальное: GPT не выдаёт произвольные тайтлы из головы. Он
помогает перевести человеческий запрос в seed strategy и баланс сигналов, но
работает в связке с локальным каталогом, validation/mapping, retrieval evidence
и fallback-логикой.

## Облачное обучение

Для тяжёлой neural/retrieval итерации использовались облачные GPU-ресурсы.
Основной cloud run:

- GPU: RTX 5090;
- модель: BERT4Rec;
- каталог: очищенные `4,970` anime;
- users: `151,651`;
- экспорт: top-500 score matrix для serving artifacts.

BERT4Rec обучался 8 эпох. Validation curve вышла на плато примерно в районе
4-6 эпох, поэтому дальнейшее увеличение числа эпох для этой конфигурации не
выглядело главным источником прироста. Более осмысленный следующий шаг был бы
не "крутить ещё 20 эпох", а менять архитектуру, objective или данные.

## Метрики

Так как результат recommender — это ранжированный feed, оценка строится вокруг
ranking metrics.

| Metric | Что измеряет | Зачем нужна | Как интерпретировать |
| --- | --- | --- | --- |
| `Recall@K` / `HitRate@K` | Попали ли hidden positive items в top-K выдачи | Проверяет candidate generation и способность системы вообще достать релевантный item | Если recall низкий, reranker уже не спасёт результат: правильного item нет в pool. `HitRate@K` — user-level вариант: есть ли хотя бы один positive в top-K. |
| `NDCG@K` | Насколько высоко релевантные items стоят в списке, с discount по позиции | Главная метрика качества финального feed | Высокий NDCG означает, что релевантные тайтлы не просто найдены, а стоят ближе к началу выдачи. |
| `MRR@K` | Позиция первого релевантного item | Полезна для UX: как быстро пользователь увидит первый хороший вариант | Чем выше MRR, тем раньше появляется первый strong recommendation. |
| `Coverage` | Какую долю каталога система реально может рекомендовать | Защищает от системы, которая повторяет только несколько популярных тайтлов | Низкий coverage может означать излишнюю популяризационную выдачу или слабую candidate diversity. |

Важно: основные ranking metrics для ranker-ablation считаются на retrieved
candidate pool. Это соответствует multi-stage архитектуре: сначала retrieval
модели формируют набор кандидатов, потом CatBoost или отдельный signal
ранжирует именно этот набор. Поэтому эти метрики отвечают на вопрос: "насколько
хорошо наш второй stage упорядочивает реальные candidates demo/inference pipeline".
Для некоторых моделей дополнительно делались full-catalog checks, но
default inference path остаётся retrieval -> reranking.

Финальное сравнение моделей на known-user ranker-ablation protocol:

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.5179 | 0.5272 | 0.7778 |
| EASE | 0.5127 | 0.5235 | 0.7603 |
| ALS | 0.4390 | 0.4566 | 0.6987 |
| MultiVAE | 0.3876 | 0.4103 | 0.6267 |
| BERT4Rec | 0.3811 | 0.4058 | 0.6308 |
| Popular | 0.1899 | 0.2151 | 0.3543 |
| Content | 0.1136 | 0.1332 | 0.1930 |

Главный вывод: `EASE` оказался очень сильным single signal. Это нормально для
данных с мощной item-item collaborative structure: пользователи часто смотрят
франшизы, похожие жанровые кластеры и тайтлы с устойчивыми совместными
паттернами.

CatBoost улучшает EASE не радикально, но стабильно. Это тоже хороший результат:
если сильный item-item baseline уже близок к потолку текущего offline-протокола,
то задача reranker — аккуратно комбинировать сигналы, а не обещать резкий
скачок метрики без нового независимого сигнала.

GPT mode в эту таблицу не включается, потому что он решает другую задачу:
query-aware reranking по natural-language запросу. Его проверяли отдельным live
audit по сценариям вроде dark psychological, adult sci-fi, battle/franchise,
cozy music и mainstream beginner. В этом audit GPT выбирал правильные семейства
сигналов (`text_description`, `gpt_candidate`, `als`, `ease`, `popular`) и
давал объяснения, но это качественная проверка продукта, а не offline NDCG
benchmark.

## Feature importance и интерпретация

Top CatBoost features:

| Feature | Importance |
| --- | ---: |
| `ease_score` | 22.84 |
| `als_score` | 21.36 |
| `bert4rec_score` | 11.00 |
| `multivae_score` | 10.48 |
| `content_score` | 9.22 |
| `user_n_rated` | 7.34 |
| `item_high_rating_share` | 2.21 |
| `item_train_count` | 1.67 |
| `popular_score` | 1.61 |

Практический вывод:

- collaborative filtering — главный источник качества;
- text/description embeddings полезны как дополнительный слой, но не заменяют
  item-item structure;
- жанры и metadata лучше работают как корректирующие признаки, чем как
  самостоятельная основа рекомендаций;
- CatBoost хорошо показывает, какие сигналы реально дают вклад.

## Интерпретация candidate-моделей для GPT

После offline-сравнения стало понятно, что вопрос не только в том, какая модель
даёт лучший `NDCG@10`. Разные candidate-модели отвечают на разные пользовательские
вопросы. Поэтому для GPT-режима была сделана отдельная интерпретация retrieval
signals: мы смотрели не только на метрики, но и на реальные выдачи моделей для
типовых запросов.

Главная гипотеза: сильная модель на user-item матрице не обязана идеально
решать natural-language задачу. Пользователи смотрят anime по разным причинам:
франшиза, мемы, сезонность, настроение, случайные рекомендации друзей, жанровые
эксперименты. Offline holdout восстанавливает будущие interactions, но не
знает, что в конкретный вечер пользователь просит "мрачное психологическое как
Monster, но без сёнен-боёв". Поэтому GPT не заменяет candidate generation, а
становится intent-aware слоем управления над уже обученными сигналами.

Интерпретация сигналов, которую мы передаём GPT:

| Signal | Как использовать |
| --- | --- |
| `catboost` | Лучший общий агрегатор по offline-метрике. Хорош для запроса "под мой профиль", но может тащить шум профиля, если пользователь сейчас просит другой тип похожести. |
| `ease` | Очень сильный item-item collaborative signal. Хорош для co-watch, франшиз, продолжений и тайтлов, которые аудитория часто смотрит вместе. Не гарантирует совпадение по mood/story. |
| `als` | Хороший taste-signal по небольшому явному профилю или prompt seed titles. Часто даёт адекватные "рядом по вкусу" кандидаты для cold-start. |
| `bert4rec` | Sequential/collaborative signal из нашего RecBole BERT4Rec. Для anonymous profile теперь есть online masked-sequence export, но на коротких профилях он оказался слабым, поэтому это secondary evidence. |
| `external_animerecbert` | Внешний MRamazan AnimeRecBERT-Hybrid. На short anonymous profiles он намного сильнее нашего BERT4Rec, поэтому добавлен как отдельный inspectable ranking signal и как evidence для GPT reranker. |
| `multivae` | Нелинейный collaborative signal и источник разнообразия. Для demo есть online inference export, но он не должен перебивать явные text/genre constraints. |
| `content` | Похожесть по metadata/content embeddings. Полезна как широкий контентный слой, но для конкретного mood/story обычно слабее description-семантики. |
| `text_description` | Лучший локальный сигнал для атмосферы, сюжета, тем, сеттинга и ограничений вроде "без школьной романтики". |
| `popular` | Safety prior для новичков и mainstream-выдачи. Для специфичных запросов это support, а не главный сигнал. |
| `gpt_candidate` | Отдельный GPT-candidater, который предлагает тайтлы из смысла запроса, а backend затем сопоставляет их с каталогом. Нужен для нишевых, семантических и плохо покрытых user-item матрицей запросов. |

Эта таблица не является декоративным описанием. Она реально используется как
`model_guide` в GPT endpoint. Сначала GPT-planner читает запрос, профиль и
найденные в промпте seed titles, затем выбирает:

- `selected_models`: какие семейства сигналов важны;
- `model_weights`: насколько сильно доверять каждому сигналу;
- `seed_strategy`: откуда строить локальные кандидаты;
- `selected_seed_anime_ids`: какие найденные в prompt/profile тайтлы реально
  использовать как основу.

Seed strategies:

| Strategy | Смысл |
| --- | --- |
| `profile_only` | Локальные модели получают только оценки пользователя. Подходит для "посоветуй под мой вкус". |
| `prompt_titles_only` | Профиль игнорируется, кандидаты строятся только от тайтлов, явно названных в запросе. Подходит для "хочу как Monster и Death Note, не учитывай мой профиль". |
| `profile_and_prompt` | Смешиваем профиль и тайтлы из запроса. Подходит, когда пользователь хочет сохранить общий вкус, но задать направление. |
| `gpt_candidates_only` | Персональные локальные seed не используются; берём global/popular context плюс catalog-matched GPT candidates. Подходит для request-only сценариев без полезного профиля. |

Это решает важный UX-кейс: если пользователь поставил высокие оценки `K-ON!` и
`Naruto`, но сейчас просит "мрачное психологическое на основе Monster и Death
Note", GPT может выбрать `prompt_titles_only`, чтобы профиль не размыл выдачу.
При этом во frontend оставлен ручной `Seed mode` для отладки и демонстрации:
`Auto`, `Profile only`, `Prompt titles`, `Profile + prompt`, `GPT candidates`.

## Ручная проверка выдач candidate-моделей

Чтобы не писать GPT-инструкции "с потолка", candidate-модели были отдельно
проверены глазами на типовых профилях. Цель была сопоставить архитектуру модели
с тем, что реально появляется в top выдачи.

Примеры observed behavior:

| Профиль / запрос | Модель | Что было видно в выдаче | Интерпретация |
| --- | --- | --- | --- |
| `Cowboy Bebop` / adult space sci-fi | `ALS` | `Samurai Champloo`, `Trigun`, `Akira`, `Black Lagoon` | Matrix factorization хорошо ловит taste-neighborhood: стильные взрослые action/sci-fi/noir тайтлы, которые часто нравятся похожей аудитории. |
| `Cowboy Bebop` / adult space sci-fi | `text_description` | Больше space/sci-fi и setting-adjacent candidates | Description embeddings лучше отвечают на "похоже по атмосфере, сеттингу и описанию", даже если co-watch сигнал слабее. |
| `K-ON!` + `Nana` / cozy music | `text_description` | Music/drama/slice-of-life candidates, ближе к смыслу запроса | Семантический текстовый сигнал полезен, когда пользователь задаёт mood и activity: музыка, уют, школьная повседневность, драма. |
| Любой request-only / beginner | `popular` | `Fullmetal Alchemist: Brotherhood`, `Attack on Titan`, `Hunter x Hunter` и другие глобальные classics | Popularity даёт безопасную mainstream-базу, но почти не понимает конкретный intent. |
| Franchise / co-watch профили | `EASE` | Часто тянет тайтлы, которые аудитория смотрит вместе, включая франшизы и большие classics | Item-item модель сильна для co-watch evidence, но может прыгать в "люди ещё смотрят это", а не в точное mood-сходство. |
| Маленький anonymous profile | `ALS`, `EASE`, `external_animerecbert`, `text_description`, `content`, `popular` | Candidates строятся напрямую от выбранных тайтлов, без proxy-user трюка | Это честнее для demo/cold-start: не притворяемся существующим пользователем, а используем только сигналы, которые можно пересчитать от prompt/profile seeds. |
| Общий профиль с несколькими оценками | `CatBoost` | Стабильный aggregate top, близкий к offline-метрике | CatBoost хорошо смешивает retrieval scores и metadata, но оптимизирует общий held-out interaction fit, а не обязательно текущий prompt intent. |

Из этой проверки появилась практическая политика для GPT:

- если запрос про настроение, сюжет, сеттинг или ограничения, GPT должен
  повышать вес `text_description` и `gpt_candidate`;
- если запрос звучит как "ещё под мой вкус", GPT может доверять `catboost` и
  `als`;
- если запрос про продолжения, франшизы или co-watch, GPT должен смотреть на
  `ease` и `als`;
- если пользователь новичок или не дал профиль, `popular` полезен как safety
  prior, но GPT-candidater должен добавить intent coverage;
- `external_animerecbert` полезен как сильный short-profile BERT signal, но GPT
  не должен слепо доверять ему в precise mood/story запросах без поддержки
  text_description;
- `bert4rec` и `multivae` доступны как online anonymous signals, но по ручным и
  offline проверкам они скорее support/diversity, чем главный signal для
  короткого профиля.

Именно это и было перенесено в `model_guide`: GPT получает не абстрактный список
моделей, а инструкцию, какую природу похожести представляет каждый signal и где
ему стоит доверять.

## Как GPT получает candidates

GPT не вызывает retrieval-модели напрямую. Поток выглядит так:

1. `POST /recommend/gpt` получает natural-language запрос и optional
   `user_ratings`.
2. GPT-planner выбирает intent, candidate signals и seed strategy.
3. Backend собирает effective profile: из user profile, prompt titles, смеси
   двух источников или пустого локального профиля.
4. Локальный inference pipeline строит candidate pool через CatBoost, EASE, ALS,
   BERT4Rec, external AnimeRecBERT, MultiVAE, popularity, content и
   description-семантику.
5. Отдельный GPT-candidater предлагает дополнительные названия anime по смыслу
   запроса.
6. Эти названия матчятся с нашим `anime_meta`. Title matching важнее
   GPT-provided id, потому что dataset `anime_id` не обязан совпадать с public
   MAL id.
7. Финальный GPT-reranker получает только catalog candidates, их metadata и
   `signal_ranks`, после чего выбирает итоговый top-k и пишет короткие причины.

В финальный prompt GPT отдаётся не сырой score каждой модели, а `signal_ranks`.
Причина простая: score у EASE, ALS, BERT4Rec, MultiVAE, popularity и text
similarity находятся в разных шкалах и напрямую несравнимы. Rank внутри
candidate pool стабильнее для LLM-интерпретации: `rank 1` означает "сильный
кандидат по этому сигналу", а не некую абсолютную вероятность.

Также добавлены guardrails:

- финальный GPT может выбирать только из предоставленных catalog candidates;
- GPT-candidater не добавляет тайтл в выдачу напрямую, а только предлагает
  название, которое backend должен сопоставить с каталогом;
- adult/Hentai items фильтруются до передачи candidates;
- если GPT вернул слишком мало валидных ids, backend добирает выдачу сильным
  локальным fallback;
- ids из GPT не считаются надёжными, если title говорит о другом тайтле.

## Audit GPT-сигналов

Для проверки был написан `scripts/audit_gpt_reranker.py`. Он прогоняет типовые
запросы и сохраняет результат в `artifacts/gpt_reranker_audit.json`: intent,
seed strategy, selected models, model weights, GPT candidate matches и финальные
рекомендации.

Проверенные сценарии:

| Scenario | Что проверяли | Ожидаемые primary signals |
| --- | --- | --- |
| Dark psychological после `Death Note` / `Monster` | Понимание mood/story и исключение action-shounen/comedy | `text_description`, `gpt_candidate`, `als` |
| Adult space sci-fi после `Cowboy Bebop` | Стиль, зрелость, sci-fi/noir, не школьная романтика | `text_description`, `als`, `gpt_candidate` |
| Battle/franchise action | Co-watch, франшизы, mainstream action | `als`, `ease`, `catboost` |
| Cozy music / slice of life | Уют, музыка, school/slice-of-life без тёмного дрифта | `text_description`, `als`, `gpt_candidate` |
| Mainstream beginner | Надёжные starter recommendations | `popular`, `catboost`, `gpt_candidate` |
| Ignore profile, use prompt titles | Проверка, что prompt titles могут перебить нерелевантный профиль | `text_description`, `gpt_candidate`, `als` |

Примеры фактической live-выдачи после доработки GPT-инструкций:

| Scenario | Выбранные сигналы GPT | Top recommendation pattern |
| --- | --- | --- |
| Dark psychological | `text_description`, `gpt_candidate`, `als`, `ease`, `content` | `Psycho-Pass`, `Serial Experiments Lain`, `Paranoia Agent`, `Higurashi`, `Steins;Gate` |
| Adult space sci-fi | `gpt_candidate`, `text_description`, `als`, `ease`, `content` | `Space Dandy`, `Samurai Champloo`, `Trigun`, `Ghost in the Shell SAC`, `Outlaw Star` |
| Battle/franchise | `gpt_candidate`, `ease`, `als`, `popular` | `My Hero Academia`, `Jujutsu Kaisen`, `Demon Slayer`, `Chainsaw Man`, `Gurren Lagann` |
| Cozy music | `gpt_candidate`, `text_description`, `als`, `ease`, `content` | `Lucky Star`, `Tari Tari`, `Aria`, `Barakamon`, `Nichijou` |
| Mainstream beginner | `popular`, `catboost`, `gpt_candidate`, `ease`, `als` | `Cowboy Bebop`, `Death Note`, `Attack on Titan`, `Steins;Gate`, `Spirited Away` |

Результат live-audit после доработок: GPT выбирал правильные семейства сигналов
для всех тестовых сценариев. В процессе audit были найдены и исправлены две
практические проблемы:

- GPT иногда писал model ids как `EASE` / `ALS`, поэтому backend теперь
  нормализует имена сигналов в lowercase canonical ids.
- GPT иногда использовал `gpt_candidate` в reasoning, но забывал указать его в
  `selected_models`; backend теперь чинит signal report, если выбранные тайтлы
  реально пришли из GPT-candidate source.

Итоговый вывод: GPT-слой не пытается заменить offline ranking objective. Он добавляет
другую продуктовую способность: переводить человеческий запрос в управляемое
смешивание retrieval signals. Это особенно важно там, где user-item матрица
хорошо знает прошлые просмотры, но плохо кодирует текущую потребность
пользователя.

## Проверка внешнего baseline

Отдельно был изучен внешний проект `MRamazan/AnimeRecBERT` /
`AnimeRecBERT-Hybrid`. Это был полезный reference, потому что он работает на
родственном anime dataset и использует BERT-style модель.

Что было сделано:

- скачан public checkpoint `AnimeRecBERT-Hybrid`;
- проверено соответствие MAL ids;
- покрытие нашего очищенного каталога: `100%`;
- модель протестирована на нашем split/protocol;
- отдельно проверена на более строгом anonymous-profile protocol, который
  имитирует frontend;
- отдельно проверено, помогает ли её score как дополнительная feature для
  CatBoost.

Результаты:

| Model / protocol | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| External AnimeRecBERT-Hybrid, candidate set | 0.3783 | 0.4014 | 0.5998 |
| External AnimeRecBERT-Hybrid, full cleaned catalog | 0.3774 | 0.3999 | 0.5973 |
| Our cloud BERT4Rec, candidate set | 0.3811 | 0.4058 | 0.6308 |

Добавление внешнего score в CatBoost:

| Ranker variant | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| Current CatBoost | 0.5179 | 0.5272 | 0.7778 |
| CatBoost + external AnimeRecBERT-Hybrid score | 0.5164 | 0.5254 | 0.7773 |

Внешний HybridBERT оказался близок к нашему BERT4Rec, но не лучше на нашем
known-user протоколе. Но на более честном anonymous-profile protocol он оказался
намного сильнее нашего BERT4Rec:

| Model / signal | NDCG@10 | NDCG@20 | HitRate@10 |
| --- | ---: | ---: | ---: |
| CatBoost full | 0.2687 | 0.2995 | 0.4698 |
| CatBoost + external AnimeRecBERT-Hybrid | 0.2662 | 0.2979 | 0.4763 |
| External AnimeRecBERT-Hybrid, positive-only | 0.2456 | 0.2768 | 0.4223 |
| Our BERT4Rec, positive-only | 0.0356 | 0.0472 | 0.0757 |

Поэтому итоговое решение смешанное: внешний BERT не заменяет CatBoost и не
улучшает его NDCG как дополнительная фича, но он полезен как отдельный
inspectable signal во frontend и как evidence для GPT reranker.

Это важная часть проекта: решение не делать внешний BERT дефолтным ranker
принято не "на глаз", а после проверки на тех же данных и метриках.

## Почему offline-метрика не вся история

Один из интересных выводов проекта: просто максимизировать similarity к test
interactions не всегда идеально соответствует тому, что хочется видеть в
интерактивном demo.

Например, collaborative item-item модели отлично ловят реальные паттерны
совместных просмотров. Но пользователю иногда интересно переключиться на другой
тип похожести:

- похожие по описанию/сюжету;
- похожие по жанрам и tags;
- похожие как продолжение или часть франшизы;
- популярные тайтлы в похожей области.

Поэтому во frontend добавлен переключатель ranking signal:

- `CatBoost final`;
- `EASE collaborative`;
- `ALS profile`;
- `BERT4Rec`;
- `AnimeRecBERT external`;
- `MultiVAE`;
- `Description similarity`;
- `Content embeddings`;
- `Popularity`.

Отдельно добавлен режим `GPT request`. Он полезен, когда пользователь формулирует
запрос словами, а не только ставит оценки. Например, можно попросить "мрачное
психологическое аниме после Monster, без сёнен-турниров", и система покажет не
только итоговую выдачу, но и intent, seed strategy, GPT candidate matches и
причины рекомендаций.

Интерфейс оставляет отдельные retrieval-сигналы доступными для диагностики:
разные модели отвечают на разные варианты вопроса "что похоже?". Финальная
метрика выбирает лучший общий ranking, но UI позволяет сравнить поведение
отдельных сигналов.

## Что получилось в MVP

На уровне инженерии:

- данные подготовлены и очищены;
- модели обучены и сохранены как artifacts;
- inference не обучает модели заново;
- есть FastAPI;
- есть Streamlit frontend;
- есть GPT endpoint для natural-language recommendations;
- есть tests;
- есть отдельный report по внешнему baseline;
- есть отдельный audit/report по GPT reranker;
- есть возможность сравнивать ranking signals в demo.

На уровне исследования:

- была проблема датасета и шумного каталога;
- была гипотеза про сильный внешний BERT baseline;
- был собственный cloud BERT4Rec run;
- было сравнение внешнего baseline на нашем протоколе;
- был CatBoost ablation;
- была интерпретация feature importance;
- была ручная и live-интерпретация candidate-моделей по типовым пользовательским
  запросам;
- эта интерпретация была превращена в `model_guide`, seed strategies и
  guardrails для GPT endpoint;
- был сделан вывод, что главный сигнал в этих данных — collaborative
  item-item structure.

## Ограничения

Проект уже можно считать завершённым как MVP, но ограничения стоит честно
проговорить:

- split не является полноценной online/time simulation;
- CatBoost benchmark считался на sample из `6,000` пользователей, а не на всех
  `151,651`, чтобы ablation был вычислительно подъёмным;
- text embeddings слабее collaborative сигналов в текущей постановке;
- GPT mode требует внешний OpenAI-compatible API key и не входит в offline NDCG
  таблицу;
- GPT-аудит пока качественный: он проверяет intent и выбор сигналов, но не
  заменяет online A/B test или user study;
- явный franchise/sequel graph пока не вынесен в отдельную модель;
- offline metrics не полностью отражают интерактивное ощущение от рекомендаций.

## Возможные следующие шаги

Если развивать проект дальше, самые разумные направления:

- explicit sequel/franchise graph;
- более строгий temporal split, если удастся надёжно восстановить timestamps;
- более сильные text encoders для описаний (`e5`, `bge`, anime/domain-specific);
- leave-one-model-out retraining для полного анализа вклада каждого retrieval
  source;
- более аккуратные "why recommended" explanations на frontend.

## Основные артефакты

- `artifacts/ranker_ablation.csv` — финальная таблица метрик;
- `artifacts/ranker_feature_importance.csv` — importance CatBoost;
- `artifacts/bert4rec/score_matrix.npz` — cloud BERT4Rec scores;
- `artifacts/bert4rec_online/` — online BERT4Rec export для anonymous serving;
- `artifacts/ease/` — EASE artifact;
- `artifacts/multivae/` — MultiVAE artifact;
- `artifacts/multivae_online/` — online MultiVAE export;
- `artifacts/external_animerecbert/` — внешний AnimeRecBERT checkpoint и mapping;
- `artifacts/content/` — content embeddings;
- `artifacts/text_semantic/` — sentence-transformer semantic features;
- `docs/external_animerecbert_mini_study.md` — внешний baseline;
- `docs/gpt_reranker_interpretation.md` — интерпретация и audit GPT-слоя;
- `docs/cloud_bert_ranker_comparison.md` — сравнение cloud BERT и ranker;
- `frontend/app.py` — Streamlit demo;
- `src/api/` — FastAPI service;
- `src/pipeline/inference.py` — demo/inference pipeline.
