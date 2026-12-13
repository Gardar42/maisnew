# Рабочие заметки разработчика (проверенные факты)

Каждый факт ниже проверен по коду установленных пакетов (`.venv/Lib/site-packages/...`)
или запуском скрипта. Источник указан в скобках.

## 1. Окружение (этап 1, 2026-12-06)

- ОС: Windows 11 Pro, PowerShell / PyCharm. Python **3.13.1** (venv `.venv`).
- Выбор Python 3.13: для всех ключевых пакетов есть колёса cp313 под Windows
  (`pip index versions`, установка прошла без сборки C++).
- Установленные версии (`pip freeze`, закреплены в `requirements.txt`):

| Пакет | Версия | Примечание |
|---|---|---|
| torch | 2.10.0 (+cpu) | см. «Совместимость» ниже |
| torchvision | 0.25.0 | зависимость BenchMARL, закреплена в паре с torch |
| torchrl | 0.11.1 | BenchMARL 1.5.2 требует `torchrl>=0.10,<0.12` |
| tensordict | 0.11.0 | torchrl 0.11.1 требует `tensordict>=0.11,<0.12` |
| benchmarl | 1.5.2 | последняя на PyPI |
| hydra-core | 1.3.8 | зависимость BenchMARL (загрузка его YAML) |
| mpe2 | 1.2.0 | источник сред MPE |
| pettingzoo | 1.28.0 | |
| gymnasium | 1.4.0 | |
| numpy / pandas / scipy | 2.5.5 / 3.1.2 / 1.18.1 | |
| matplotlib / imageio | 3.11.2 / 2.38.2 | |
| pygame-ce | 2.5.8 | **не `pygame`**: mpe2 зависит от `pygame-ce`; оба дают модуль `pygame` и конфликтуют |
| PyYAML / tqdm | 6.0.4 / 4.70.1 | |
| pytest / ruff | 9.2.0 / 0.17.6 | |

### Совместимость torch ↔ torchrl (важно)

- `pip install benchmarl` сам поставил torch 2.15.0 (у torchrl ограничение только `torch>=2.1`).
  С ним `import torchrl._torchrl` падает: `ImportError: DLL load failed ... Не найдена указанная процедура`
  — C++-расширение torchrl (приоритетные буферы и др.) собрано под другую версию torch.
- README torchrl 0.11.1 (METADATA, стр. ~1246): «roughly compatible with any pytorch version >= 2.1»,
  «C++ binaries … only work with PyTorch 2.7.0 and above» — точная пара не указана.
- Проверено опытом: с **torch 2.10.0** расширение загружается (`C++ ext ok`). Поэтому torch и
  torchvision закреплены в `requirements.txt` явно.

### Лицензии (файлы LICENSE / METADATA в dist-info)

| Пакет | Лицензия |
|---|---|
| benchmarl | MIT |
| torchrl | MIT |
| tensordict | MIT (файл LICENSE; в METADATA указано «BSD») |
| torch | BSD-3-Clause |
| mpe2, pettingzoo, gymnasium | MIT |
| hydra-core | MIT |
| pygame-ce | LGPL-2.1 (только в версии с mpe2, удаляется) |
| vmas | **GPLv3** (`vmas-1.5.2.dist-info/licenses/LICENSE`) |

Лицензия репозитория — **GPLv3** (решение пользователя, совместимо с VMAS). `LICENSE` — полный
неизменённый текст GPLv3, скопирован из `vmas-1.5.2.dist-info/licenses/LICENSE` (674 строки).

Все — свободное открытое ПО. Логгер wandb не используется (по умолчанию в BenchMARL
`loggers: [csv, wandb]` — в нашем конфиге будет только `csv`).

## 2. Источник сред MPE — УСТАРЕЛО (mpe2), см. раздел 9 (VMAS)

- Используем **mpe2 1.2.0 + pettingzoo 1.28.0** (откат на pettingzoo 1.24.3 не понадобился:
  TorchRL `PettingZooWrapper` работает, выдаёт только предупреждение «tested using 1.24.3»).
- **Расхождение с ТЗ по версиям сред:** в mpe2 1.2.0 есть `simple_spread_v4` и `simple_tag_v4`,
  `_v3` отсутствуют. `simple_speaker_listener_v4` и `simple_reference_v3` — как в ТЗ.
  Разница v4 и v3 (докстринги `mpe2/simple_spread/simple_spread.py`, `mpe2/simple_tag/simple_tag.py`,
  раздел «Episode-end version change»): v4 при успехе на последнем шаге ставит termination вместо
  truncation — только при `terminate_on_success=True`. Мы оставляем `terminate_on_success=False`
  (по умолчанию), поэтому динамика и окончание эпизода совпадают с v3. Новые опции v4
  (`curriculum`, частичная наблюдаемость `num_*_neighbors`, `radius`) не используем — по умолчанию выключены.
- Встроенные задачи BenchMARL для MPE (`benchmarl/environments/pettingzoo/common.py`) создают среду через
  `torchrl.envs.PettingZooEnv(task=...)`, который импортирует `pettingzoo.mpe`
  (`torchrl/envs/libs/pettingzoo.py`, стр. 41) — в pettingzoo 1.28 его нет. Поэтому наши задачи
  создают среду mpe2 сами и оборачивают в `torchrl.envs.PettingZooWrapper` (как и требует ТЗ).

## 3. УСТАРЕЛО: вывод `inspect_envs.py` для mpe2 (50 эпизодов случайной политики, сиды 0–49)

`max_cycles=25`, дискретные действия, эпизод — ровно 25 шагов во всех средах.

| Среда | Агенты | obs | act | state | Группы TorchRL по умолчанию | Награда случайной политики (на агента за эпизод) |
|---|---|---|---|---|---|---|
| spread N=3 | agent_0..2 | 18 | 5 | 54 | `agent`: 3 | ≈ −27.2 |
| spread N=5 | agent_0..4 | 30 | 5 | 150 | `agent`: 5 | ≈ −36.3 |
| spread N=7 | agent_0..6 | 42 | 5 | 294 | `agent`: 7 | ≈ −42.3 |
| tag N=3 | adversary_0..2, agent_0 | 16 / 14 | 5 | 62 | `adversary`: 3, `agent`: 1 | хищник 1.2, жертва −13.4 |
| tag N=5 | adversary_0..4, agent_0 | 20 / 18 | 5 | 118 | `adversary`: 5, `agent`: 1 | хищник 3.6, жертва −13.6 |
| tag N=7 | adversary_0..6, agent_0 | 24 / 22 | 5 | 190 | `adversary`: 7, `agent`: 1 | хищник 4.4, жертва −17.0 |
| speaker_listener | speaker_0, listener_0 | 3 / 11 | 3 / 5 | 14 | `speaker`: 1, `listener`: 1 | −46.8 (общая) |
| reference | agent_0, agent_1 | 21 | 50 | 42 | `agent`: 2 | −32.2 / −30.1 |

- TorchRL-обёртка (`_get_default_group_map`, `torchrl/envs/libs/pettingzoo.py` стр. 232) группирует
  имена вида `name_int` по префиксу: группы называются **`agent`, `adversary`, `speaker`, `listener`**
  (в единственном числе, не `agents`/`adversaries`, как в таблице ТЗ). Внутри каждой группы пространства
  одинаковые. На этапе 2 задаём `group_map` явно (имена групп — решение этапа 2, запишется сюда).
- `TorchRL rollout` со случайными действиями проходит во всех 8 конфигурациях (критерий этапа 1).

## 4. УСТАРЕЛО: раскладка наблюдений, действий и состояния (код сценариев mpe2)

Все позиции относительные, кроме `self_pos`. Размеры — `Entity.size`, по умолчанию 0.05 (`_mpe_utils/core.py`).

- **spread** (`simple_spread/simple_spread.py`): obs = `[self_vel(2), self_pos(2), landmark_rel(2N),
  other_agent_rel(2(N−1)), comm(2(N−1))]`, итого `6N`. Агенты молчат (`silent=True`, `dim_c=2`), поэтому
  слоты `comm` всегда нули. Радиус агента **0.15**, ориентира 0.05 (по умолчанию). Столкновение —
  `dist < size_a + size_b` = 0.3. Встроенный «успех» сценария (`CAPTURE_RADIUS`, `benchmark_data`) — 0.1.
  Награда: `0.5·global + 0.5·local`, global = −Σ_ориентиров min_агентов dist, local = −1 за каждое столкновение.
- **tag** (`simple_tag/simple_tag.py`): obs = `[self_vel(2), self_pos(2), obstacle_rel(2·2),
  other_agent_rel(2·(N_all−1)), good_agent_vel(2·num_good, без себя)]` → хищник `10+2N`, жертва `8+2N`.
  Радиусы: хищник 0.075, жертва 0.05, препятствие 0.2. Скорость/ускорение: хищник 1.0/3.0, жертва 1.3/4.0.
  Контакт хищник–жертва: `dist < 0.125`. Хищник +10 за контакт (общая для хищников, `adversary_reward`),
  жертва −10 за контакт и штраф за выход за |x|>0.9.
- **speaker_listener** (`simple_speaker_listener/simple_speaker_listener.py`): `dim_c=3` (3 символа).
  Говорящий: obs = цвет целевого ориентира (3), неподвижен, действие `Discrete(3)` = символ.
  Слушающий: obs = `[self_vel(2), landmark_rel(3·2), comm(3)]` = 11, молчит, действие `Discrete(5)`.
  Награда общая: −(dist слушающего до цели)². Радиус агентов 0.075, ориентиров 0.04.
- **reference** (`simple_reference/simple_reference.py`): `dim_c=10` (10 символов), оба агента говорят и двигаются.
  obs = `[self_vel(2), landmark_rel(3·2), goal_color(3), comm_другого(10)]` = 21.
  Действие `Discrete(50)`: разложение в `SimpleEnv._execute_world_step` (`_mpe_utils/simple_env.py`):
  **`move = a % 5`, `symbol = a // 5`**. Цель агента i — ориентир `goal_b`, о котором знает *другой* агент.
  Радиусы по умолчанию 0.05.
- **state()** (`SimpleEnv.state`): конкатенация наблюдений всех агентов в порядке `possible_agents`
  (размерности см. таблицу выше). TorchRL кладёт её в ключ `"state"` при `return_state=True`.

## 5. BenchMARL 1.5.2 — проверенное API

- `Experiment(task=..., algorithm_config=..., model_config=..., critic_model_config=..., seed=..., config=...,
  callbacks=...)`; `task` может быть экземпляром `TaskClass` напрямую
  (`benchmarl/experiment/experiment.py`, стр. 339–359) — регистрировать задачу в Hydra не нужно.
- Наследник `benchmarl.environments.pettingzoo.common.PettingZooClass` с переопределённым `get_env_fun`
  (возвращает `PettingZooWrapper(mpe2...)`) и `max_steps` обучает IPPO и MAPPO на spread N=3
  (временный скрипт: 2 итерации × 1000 кадров, ≈1.3 с/итерацию на CPU, CSV-логи пишутся).
- Перезагрузка без Hydra: `Experiment.reload_from_file(restore_file)` (стр. 1021), ищет
  `config.pkl` в `restore_file/../../`. Значит, класс задачи должен быть импортируемым на уровне модуля (pickle).
- Callback: `benchmarl.experiment.callback.Callback.on_evaluation_end(self, rollouts: List[TensorDictBase])`.
- Значения `conf/experiment/base_experiment.yaml` по умолчанию, важные для нас: `lr=5e-5`, `gamma=0.99`,
  `on_policy_collected_frames_per_batch=6000`, `on_policy_n_envs_per_worker=10`,
  `on_policy_n_minibatch_iters=45`, `on_policy_minibatch_size=400`, `max_n_frames=3_000_000`,
  `evaluation_interval=120_000`, `evaluation_episodes=10`, `evaluation_static=False`, `render=True`,
  `loggers=[csv, wandb]`, `checkpoint_at_end=False`, `exclude_buffer_from_checkpoint=False`,
  `share_policy_params=True`, `prefer_continuous_actions=True` (нам нужно `False` или задача без
  непрерывных действий).
- Структура вывода: `save_folder/<algo>_<task>_mlp__<hash>_<date>/{config.pkl, <same>/scalars/*.csv}`,
  например `eval_reward_episode_reward_mean.csv`, `collection_agent_reward_episode_reward_mean.csv`,
  `timers_*`. Имена групп входят в имена файлов.

## 6. УСТАРЕЛО: собственные задачи на mpe2 (этап 2 версии с PettingZoo)

- `MpeTask(PettingZooClass)`: наследует от BenchMARL логику спецификаций (`observation_spec`,
  `state_spec`, `action_spec`, ...), переопределяет создание среды (`get_env_fun` →
  `functools.partial(make_torchrl_env, ...)`, сериализуется для `config.pkl`), `supports_*_actions`
  (только дискретные), `has_state=True`, `max_steps=max_cycles`, `env_name()="mpe"`.
  Имя задачи BenchMARL — `SPREAD`, `TAG`, `SPEAKER_LISTENER`, `REFERENCE`; папки логов вида
  `ippo_spread_mlp__<hash>_<date>`.
- **Явный `group_map`** (имена из ТЗ): spread, reference → `agents`; tag → `adversaries` (хищники),
  `agents` (жертва); speaker_listener → `speaker`, `listener`.
- Среда всегда создаётся с `render_mode="rgb_array"`: в mpe2 это отрисовка в памяти без окна
  (`SimpleEnv.__init__` инициализирует только `pygame.freetype`), кадр строится лишь при вызове `render()`.
- `make_task(task, n=None, **overrides)`: для `speaker_listener`/`reference` `n` игнорируется с `UserWarning`.
- Проверено чтением `benchmarl/algorithms/mappo.py` (стр. 275–305) и `ippo.py`: критик MAPPO при наличии
  `state_spec` получает **только** `state` (`centralised=True, input_has_agent_dim=False`), критик IPPO —
  локальное наблюдение. Прогоном на spread N=3 (вход первого `Linear`): актор 18/18, критик
  **IPPO 18, MAPPO 54** — централизованный вход есть только у MAPPO.
- Настройки алгоритмов по умолчанию (`conf/algorithm/{ippo,mappo}.yaml`) идентичны: `share_param_critic=True`,
  `clip_epsilon=0.2`, **`entropy_coef=0.0`**, `critic_coef=1.0`, `lmbda=0.9`, `loss_critic_type=l2`,
  `minibatch_advantage=False`.
- Короткое обучение spread N=3 (5 итераций × 2000 кадров, 10 минибатч-итераций, сид 0, временный
  скрипт): ≈2.5 с/итерацию, оба алгоритма работают без ошибок; средний return сбора на 5-й итерации
  IPPO −23.4, MAPPO −23.0 (случайная политика ≈ −27.2; это один короткий прогон, не результат).
  Побитовое совпадение IPPO/MAPPO на этапе 1 исчезло — это был эффект 2 крошечных обновлений.

## 7. Этап 3: конфиги, train, sanity

- BenchMARL `*.get_from_yaml` открывает YAML без `encoding` → на Windows cp1251, падает на русских
  комментариях. `marl.config.load_yaml` читает UTF-8 сам и повторяет их логику
  (`defaults` удаляется, для модели — `parse_model_config`).
- `evaluation_interval=60_000`; бюджет округляется вверх до кратного (0.5 млн → 540 тыс.),
  оценка выполняется на итерации 0 и далее каждые 60 тыс. кадров (`experiment.py`, стр. ~777).
- `torch.get_num_threads()` после `run()` возвращает больше 1: `SerialEnv.close()` torchrl поднимает
  число потоков (`batched_envs.py`, стр. ~1044). Обучение идёт с заданным числом; в `run_info.json`
  пишется значение до запуска.
- Скорость: 4 запуска параллельно по 1 потоку, ≈350–400 кадров/с на запуск
  (540 тыс. кадров ≈ 23–26 мин), включая оценки по 100 эпизодов.
- Уровень «слушающий в центре»: слушающий стоит в центроиде трёх ориентиров весь эпизод
  (награда шага −d², d — расстояние центроид–цель). По награде этот уровень недостижим для любой
  политики, которая стартует в случайной точке; корректное сравнение — по `final_dist`.

Результаты `experiments/sanity.py` (сид 0, 540 тыс. кадров, оценка 100 эпизодов, сиды 10000+):

| | случайная | v1 IPPO | v1 MAPPO | v2 IPPO | v2 MAPPO |
|---|---|---|---|---|---|
| spread team_return | −26.2…−27.1 | −21.1 | −19.6 | −23.6 | −21.6 |
| spread mean_min_dist | 2.06…2.13 | 1.67 | 1.56 | 1.86 | 1.69 |
| spread coverage@0.15 | 0.03…0.04 | 0.05 | 0.07 | 0.04 | 0.07 |
| speaker_listener team_return (центр −11.5) | −45.9 | −16.7 | −15.9 | −20.0 | −15.2 |
| speaker_listener final_dist (центр 0.61) | 1.31 | 0.59 | 0.55 | 0.64 | **0.42** |

v1 — значения BenchMARL по умолчанию (`lr=5e-5`, `entropy_coef=0`); v2 — общий набор
`lr=3e-4`, `entropy_coef=0.01` для обоих алгоритмов (согласовано с пользователем).
В v2 spread выходит на плато уже к ~150 тыс. кадров, но на низком уровне; clip_fraction растёт
до ~0.3 и KL до ~0.05 к концу (обновления агрессивные), энтропия политики spread ≈1.0
(максимум ln5≈1.61), explained variance критика ≈0.98.

## 8. Переход на VMAS: проба скорости (2026-12-06)

Установлен `vmas==1.5.2` (лицензия **GPLv3**, METADATA; зависимости: gym 0.26.2, pyglet 1.5.27).
Процессор: AMD Ryzen 5 7500F, 6 ядер / 12 потоков. Все замеры — 1 поток torch, MAPPO, сид 0,
`max_steps=25`, `on_policy_collected_frames_per_batch=6000`, без оценки, среднее по итерациям 2…5
из `timers_collection_time.csv` / `timers_training_time.csv` (временные скрипты в scratchpad).

spread N=3, MAPPO, минибатчи по умолчанию (45 × 400):

| Среда | Параллельных сред | Сбор, с/итер. | Кадров/с при сборе | Обучение, с/итер. | Итого кадров/с |
|---|---|---|---|---|---|
| VMAS | 60 | 0.32 | 18 600 | 7.49 | 768 |
| VMAS | 240 | 0.12 | 49 500 | 7.52 | 785 |
| VMAS | 600 | 0.08 | 73 200 | 7.50 | 791 |
| PettingZoo (mpe2) | 10 (SerialEnv) | 5.85 | 1 025 | 6.51 | 485 |

**Вывод:** сбор в VMAS в 50–70 раз быстрее, но при настройках по умолчанию узкое место — шаг
обучения PPO (≈150 мс на шаг оптимизатора почти независимо от размера минибатча). Итого VMAS
быстрее только в 1.6 раза.

Влияние размера минибатча (VMAS spread N=3, 240 сред; число эпох одинаковое: 45×400 = 9×2000 = 3 прохода):

| Потоков | Минибатч | Обучение, с/итер. | Итого кадров/с |
|---|---|---|---|
| 1 | 45 × 400 | 7.65 | 772 |
| 1 | 9 × 2000 | 1.32 | 4 165 |
| 4 | 45 × 400 | 4.80 | 1 223 |
| 4 | 9 × 2000 | 0.69 | 7 540 |

Для PettingZoo с минибатчем 9×2000 потолок задаёт сбор: ≈6000/(5.85+1.3) ≈ 840 кадров/с.

VMAS, 1 поток, 240 сред, минибатч 9 × 2000:

| Задача | Сбор, с | Обучение, с | Итого кадров/с | Вход критика MAPPO (первая группа) |
|---|---|---|---|---|
| spread N=3 | 0.13 | 1.41 | 3 908 | 42 = 3×14 |
| spread N=7 | 0.32 | 2.91 | 1 856 | 210 = 7×30 |
| tag N=3 | 0.40 | 2.00 | 2 500 | 48 = 3×16 (только хищники) |
| tag N=7 | 0.87 | 3.47 | 1 382 | 168 = 7×24 (только хищники) |
| speaker_listener | 0.10 | 1.36 | 4 118 | **3** (только говорящий) |

Прогноз полной сетки (220 запусков, бюджет 2 млн кадров, N=5 интерполирован, без оценки):
≈50 процессорных часов → на 3 ПК × 6 процессов ≈ 2.8 ч на ПК (без учёта конкуренции процессов за память).

### Факты VMAS / BenchMARL (по коду)

- Встроенные задачи: `benchmarl.environments.VmasTask.SIMPLE_SPREAD` и т. д., класс `VmasClass`
  (`benchmarl/environments/vmas/common.py`): `VmasEnv(scenario=self.name.lower(), num_envs, ...,
  categorical_actions=True, clamp_actions=True, **config)`; `state_spec()` → **None**.
- Без `state` критик MAPPO (`mappo.py`, стр. 288–305) централизован **только внутри группы**
  (вход — наблюдения агентов своей группы). Подтверждено замером: speaker_listener — вход 3,
  tag — только хищники. Для честного MAPPO нужна своя задача с глобальным состоянием.
- Параметры (`benchmarl/conf/task/vmas/*.yaml`, сценарии `vmas/scenarios/mpe/*.py`):
  spread — `n_agents`, `obs_agents`, `max_steps` (по умолчанию 100); tag — `num_good_agents`,
  `num_adversaries`, `num_landmarks`, `shape_agent_rew`, `shape_adversary_rew`, `agents_share_rew`,
  `adversaries_share_rew`, `observe_same_team`, `observe_pos`, `observe_vel`, `bound`,
  `respawn_at_catch`; speaker_listener, reference — только `max_steps`.
- Дискретное движение в VMAS — **9 действий** (`discrete_action_nvec` = [3, 3]), а не 5, как в MPE.
  Говорящий: `Discrete(27)` = 9 × 3 символа; reference: `Discrete(90)` = 9 × 10.
  Разложение плоского индекса (`vmas/simulator/environment/environment.py`, стр. ~655): компоненты
  по порядку `nvec + [dim_c]`, символ = `a % dim_c`.
- Встроенная связь: при `silent=False` и `dim_c>0` дискретный символ превращается в one-hot
  `agent.action.c`, затем `World._update_comm_state` копирует его в `agent.state.c` (core.py, стр. 2910).
- spread VMAS отличается от MPE: награда полностью общая (нет `local_ratio`), слагаемое
  «−Σ min dist» прибавляется N раз (оно внутри цикла по агентам), штраф −1 за каждую пару в контакте.
  Наблюдение: `[pos(2), vel(2), landmark_rel(2N), other_rel(2(N−1))]` = 4N+2 (N=3: 14; N=7: 30). Радиус агента 0.15.
- Группы VmasEnv по умолчанию: spread/reference `agents`; tag `adversary`, `agent`;
  speaker_listener `speaker`, `listener`.

- Хук сценария `BaseScenario.process_action(agent)` (`vmas/simulator/scenario.py`, стр. 383) вызывается
  после разбора действия — через него можно подменять `agent.action.c` для абляции.
- **Отрисовка VMAS не работает на Python 3.13 / Windows:** `env.render(mode="rgb_array")` →
  импорт pyglet 1.5.27 падает (`pyglet/com.py`: `NameError: name 'COMPointer' is not defined`).
  Для демо нужна своя отрисовка (matplotlib по позициям из `world`) или проверка на Python 3.12.

## 9. Этап 1 на VMAS (2026-12-06)

- Зависимости: `vmas==1.5.2` добавлен в `requirements.txt`; `mpe2`, `pettingzoo`, `gymnasium`, `pygame-ce`
  убраны (из venv удаляются на этапе 2 вместе со старым `tasks.py`). Общий конфиг: 240 сред × 25 шагов =
  6000 кадров на итерацию, минибатчи 9 × 2000 (утверждено), `lr=3e-4`, `entropy_coef=0.01`.
- GPU: NVIDIA GeForce RTX 4060, 8 ГБ, драйвер 621.01. Установлен `torch 2.10.0+cpu`
  (`torch.cuda.is_available() = False`); для замера `cuda` на этапе 3 нужна CUDA-сборка torch 2.10.0
  с индекса PyTorch.

### Вывод `experiments/inspect_envs.py` (батч 100 сред, `max_steps=25`, случайные действия, `torch.manual_seed(0)`)

Параметры — из `benchmarl/conf/task/vmas/*.yaml` + `max_steps=25` + N.

| Задача | Группы (агенты) | obs | act | Σ obs всех агентов (state) | Награда случайной политики за эпизод |
|---|---|---|---|---|---|
| spread N=3 | `agents` (3) | 14 | 9 | 42 | −144.6 (общая) |
| spread N=5 | `agents` (5) | 22 | 9 | 110 | −314.1 |
| spread N=7 | `agents` (7) | 30 | 9 | 210 | −514.0 |
| tag N=3 | `adversary` (3), `agent` (1) | 16 / 14 | 9 | 62 | хищник +3.6 (общая), жертва −3.6 |
| tag N=5 | `adversary` (5), `agent` (1) | 20 / 18 | 9 | 118 | +4.8 / −4.8 |
| tag N=7 | `adversary` (7), `agent` (1) | 24 / 22 | 9 | 190 | +5.4 / −5.4 |
| speaker_listener | `speaker` (1), `listener` (1) | 3 / 11 | 27 / 9 | 14 | −53.4 (общая) |
| reference | `agents` (2) | 21 | 90 | 42 | −52.5 (общая) |

Критерий этапа 1 выполнен: все четыре задачи создаются батчем сред и проходят эпизод со случайными действиями.

### Наблюдения и награды VMAS (код `vmas/scenarios/mpe/*.py`)

- **spread:** obs = `[pos(2), vel(2), landmark_rel(2N), other_rel(2(N−1))]` = 4N+2. Награда общая для всех:
  `rew = Σ_агентов (−Σ_ориентиров min_dist) − Σ_пар контактов`, т. е. слагаемое расстояний умножено на N
  (оно внутри цикла по агентам), штраф −1 за каждую упорядоченную пару в контакте. Радиус агента 0.15,
  ориентира 0.05 (по умолчанию).
- **tag:** obs = `[vel(2), pos(2), obstacle_rel(2·2), other_rel(2·(N_all−1)), good_vel(2·num_good, без себя)]`.
  Хищник +10 за контакт с жертвой; при `adversaries_share_rew=True` награда хищников — сумма по всем
  хищникам (общая). Жертва −10 за каждый контакт (`agents_share_rew=False`), штрафа за выход за
  границу нет (в MPE был штраф `bound`), вместо него мир ограничен физически: `World(x_semidim=bound,
  y_semidim=bound)`, `bound=1.0`. Радиусы: хищник 0.075, жертва 0.05, препятствие 0.2;
  `u_multiplier` 3.0/4.0, `max_speed` 1.0/1.3.
- **speaker_listener:** говорящий obs = цвет цели (3), неподвижен, действие 27 = 9 (фиктивное движение) × 3
  символа; слушающий obs = `[vel(2), landmark_rel(3·2), comm(3)]` = 11, действие 9. Награда общая:
  `−2·dist(слушающий, цель)` (цикл по 2 агентам, расстояние **не** в квадрате, в отличие от MPE).
- **reference:** obs = `[vel(2), landmark_rel(3·2), goal_color(3), comm_другого(10)]` = 21, действие 90 = 9 × 10.
  Награда общая: `−(dist₀ + dist₁)`, где dist_i — расстояние до цели агента i.
- **Важная особенность:** в speaker_listener и reference цели выбираются в `reset_world_at` **одним
  `torch.randint(...).item()` на весь батч** и только при полном сбросе (`env_index is None`); при сбросе
  одной среды (`reset_at`) цели не меняются. TorchRL `VmasEnv._reset` (`torchrl/envs/libs/vmas.py`,
  стр. 465–478) делает полный сброс, когда сбрасываются все среды — при фиксированной длине эпизода это
  всегда так. Итог: цель меняется каждый эпизод, но **одинакова во всех средах батча** (подтверждено
  `inspect_envs.py`: «цели после сброса одни на весь батч»). Так как итерация обучения = 1 эпизод × 240
  сред, каждое обновление видит одну цель; оценка по 100 средам — тоже одна цель. Требует решения на этапе 2.

## 10. Этап 2 на VMAS: задачи (2026-12-07)

- `src/marl/tasks.py`: `MarlVmasTask(VmasClass)`. Параметры по умолчанию — `VmasTask.<X>.get_task().config`
  (yaml BenchMARL) + `max_steps=25`; `n` → `n_agents` (spread) / `num_adversaries` (tag).
  Фабрика `make_vmas_env` = `TransformedEnv(VmasEnv(...), GlobalStateTransform(group_map))`.
  BenchMARL для батч-сред не оборачивает их в `SerialEnv` (`experiment.py`, стр. ~490: проверка
  `test_env.batch_size == ()`).
- **`state`** = конкатенация `(group, "observation")` всех групп в порядке `group_map`
  (`GlobalStateTransform`). `state_spec` берётся из `full_observation_spec_unbatched`;
  из `observation_spec`/`info_spec` ключ `state` удаляется. `has_render=False`.
- Тест 7 (`tests/test_critic.py`, вход первого `Linear` критика):

| Задача | IPPO | MAPPO |
|---|---|---|
| spread N=3 | agents 14 | agents 42 |
| tag N=3 | adversary 16, agent 14 | adversary 62, agent 62 (хищники видят жертву) |
| speaker_listener | speaker 3, listener 11 | speaker 14, listener 14 (говорящий видит слушающего) |
| reference | agents 21 | agents 42 |

- **Цели в каждой среде свои** (решение пользователя): `marl.scenarios.SpeakerListenerScenario`,
  `ReferenceScenario` — наследники сценариев VMAS; цель — тензор `goal_idx` (`[batch]` / `[batch, 2]`),
  выбирается при полном сбросе для всех сред и при `reset_at` для одной. Награды и наблюдения — по
  формулам VMAS (speaker_listener: `−len(agents)·dist`; reference: `−(dist₀+dist₁)`), цвета ориентиров
  те же, что в `reset_world_at` VMAS. Тест: в батче 240 и 100 сред встречаются все 3 цели, после
  сброса цели меняются.
- **Движение говорящего ни на что не влияет** (проверено): в VMAS говорящий создан с `movable=False`,
  и тест `test_speaker_movement_has_no_effect` гоняет две одинаковые среды, где у говорящего
  различаются только 9 вариантов движения (`a = move·3 + symbol`): позиция говорящего не меняется,
  наблюдения и награды слушающего побитово совпадают. Лишние 9 вариантов движения — избыточность
  пространства действий (27 вместо 3), на среду она не влияет, но политика говорящего распределяет
  вероятность по 9 эквивалентным действиям на каждый символ.
- Удалены из venv: `mpe2`, `pettingzoo`, `pygame-ce`, `gymnasium`, `Farama-Notifications`.
- Короткое обучение через `python -m marl.train` (60 тыс. кадров = 10 итераций, 1 поток, 240 сред):
  spread N=3 IPPO 21.3 с (2 800 кадров/с, первый запуск), MAPPO 15.0 с (4 000 кадров/с);
  speaker_listener IPPO/MAPPO ≈14.6 с (≈4 100 кадров/с) — без ошибок, CSV пишутся.
- `experiments/sanity.py` ещё использует API версии с mpe2 — переписывается на этапе 3.

## 11. Этап 3 на VMAS (2026-12-07)

### CUDA
- Установлен `torch==2.10.0+cu128`, `torchvision==0.25.0+cu128` (индекс download.pytorch.org/whl/cu128,
  `--no-deps`); `torch.cuda.is_available() = True`, RTX 4060; C++-расширение torchrl загружается.
  В `requirements.txt` остаётся `torch==2.10.0` (CPU-сборка с PyPI) — CUDA-сборка ставится отдельно.
- spread N=3 MAPPO, 120 тыс. кадров, 1 поток CPU, 240 сред, минибатчи 9×2000:

| Устройства | Время, с | Кадров/с | Сбор, с/итер. | Обучение, с/итер. |
|---|---|---|---|---|
| всё на CPU | 30.1 | 3 993 | 0.127 | 1.350 |
| `train_device=cuda` | 7.1 | 16 869 | 0.126 | 0.200 |
| `train_device=cuda`, `sampling_device=cuda` | 11.2 | 10 696 | 0.301 | 0.206 |

- 6 процессов одновременно (сиды 0–5, 120 тыс. кадров каждый, время с запуском процессов):
  CPU — 48.5 с, суммарно 14 854 кадров/с; `train_device=cuda` — 16.1 с, суммарно **44 801 кадров/с** (×3).
- Решение (по указанию пользователя): `train_device: cuda` в `configs/experiment.yaml`, сбор на CPU.
  Без GPU `marl.config` откатывается на CPU с предупреждением.

### Планки spread N=3 (100 эпизодов, сиды 10000+, батч VMAS)

Метрики по позициям из `world`: `mean_min_dist` — среднее по шагам Σ_ориентиров min_агентов dist;
`coverage` — доля ориентиров с ближайшим агентом ближе 0.15 (радиус агента) на последнем шаге;
`collisions` — пары агентов в контакте, сумма по шагам. Эвристика: оптимальное назначение
агент→ориентир (scipy `linear_sum_assignment`) в начале эпизода и движение к нему по знаку
`delta − 0.6·vel` с мёртвой зоной 0.03.

| max_steps | Политика | coverage | mean_min_dist | team_return |
|---|---|---|---|---|
| 25 | случайная | 0.05 | 1.864 | −140.2 |
| 25 | эвристика | 0.75 | 1.054 | −80.6 |
| 50 | случайная | 0.06 | 1.880 | −283.1 |
| 50 | эвристика | **1.00** | 0.613 | −99.0 |
| 100 | случайная | 0.04 | 1.923 | −578.7 |
| 100 | эвристика | **1.00** | 0.341 | −119.6 |

**Почему при 25 шагах покрытие эвристики только 0.75:** агенты VMAS медленные — `u_range=1`,
`u_multiplier=1`, масса 1, `drag=0.25`, `dt=0.1` → установившаяся скорость ≈0.56 ед./с (замер), т. е.
≈1.4 ед. за 25 шагов. Ориентиры, назначенные ближе 1.0 от старта, покрываются в 98% эпизодов,
дальше 1.0 — в 15%. В MPE ускорение было в 5 раз больше (`sensitivity=5`), поэтому там хватало 25 шагов.
Ошибки в метрике или пороге нет; ограничение — длина эпизода. BenchMARL по умолчанию для VMAS
использует `max_steps=100`.

speaker_listener (25 шагов): случайная — final_dist 1.110, return −54.8; «слушающий в центроиде» —
final_dist 0.605, return −30.3.

### Решение: `max_steps = 100` во всех четырёх задачах (решение пользователя, 2026-12-07)

Как в BenchMARL по умолчанию для VMAS. `marl.tasks.MAX_STEPS = 100`; `on_policy_n_envs_per_worker: 60`
(60 × 100 = 6000 кадров на итерацию). Оценка — батч из 100 сред × 100 шагов.

### Планки для отчёта при 100 шагах (`experiments/sanity.py --baselines-only`, 100 эпизодов, сиды 10000+)

| Задача | Политика | coverage | mean_min_dist | collisions | team_return |
|---|---|---|---|---|---|
| spread N=3 | случайная | 0.057 | 1.932 | 0.71 | −581.1 |
| spread N=3 | эвристика | 1.000 | 0.341 | 8.66 | −119.6 |
| spread N=5 | случайная | 0.058 | 2.515 | 3.94 | −1265.5 |
| spread N=5 | эвристика | 0.994 | 0.461 | 35.05 | −300.5 |
| spread N=7 | случайная | 0.099 | 2.953 | 8.56 | −2084.1 |
| spread N=7 | эвристика | 0.989 | 0.569 | 74.54 | −547.2 |

Эвристика не избегает столкновений (коллизии высокие), поэтому по `team_return` она не обязательно
верхняя граница; верхняя планка — по `coverage` и `mean_min_dist`.

| speaker_listener | final_dist | team_return |
|---|---|---|
| случайная | 1.122 | −220.9 |
| слушающий в центроиде весь эпизод | 0.605 | −121.0 |

### Обучение 5 млн кадров (5.04 млн, сид 0, 100 шагов, `train_device=cuda`, 4 процесса одновременно)

Оценка обученных политик — 100 эпизодов, сиды 10000+, детерминированные действия (`results/sanity/summary.csv`,
кривые `results/sanity/curves.png`, GIF `results/sanity/*.gif`). Время обучения — 530–630 с на запуск.

| Задача | Политика | mean_min_dist | coverage | collisions | final_dist | team_return |
|---|---|---|---|---|---|---|
| spread N=3 | случайная | 1.929 | 0.05 | 1.07 | | −580.9 |
| spread N=3 | эвристика | 0.341 | 1.00 | 8.66 | | −119.6 |
| spread N=3 | IPPO | 1.570 | 0.10 | 24.3 | | −519.5 |
| spread N=3 | MAPPO | 1.243 | 0.20 | 0.33 | | −373.4 |
| speaker_listener | случайная | | | | 1.179 | −224.8 |
| speaker_listener | в центроиде | | | | 0.605 | −121.0 |
| speaker_listener | IPPO | | | | 0.606 | −128.5 |
| speaker_listener | MAPPO | | | | 1.115 | −213.5 |

- Кривые: spread MAPPO к концу ещё растёт (≈ −440 → −390 за последний 1 млн кадров), IPPO почти на плато
  (≈ −520). speaker_listener IPPO выходит на плато ≈ −135 с 3 млн кадров (уровень «в центроиде»),
  MAPPO после ≈1.5 млн кадров **ухудшается** (−165 → −205).
- GIF spread MAPPO: в части эпизодов один из трёх агентов уходит за пределы видимой области (±1.6),
  два других стоят у ориентиров; критерий «агенты расходятся по разным ориентирам» не выполнен.
- Исправлено: `marl.evaluate.load_experiment` перезагружает модель на CPU (`restore_map_location`,
  устройства в патче) — иначе политика оставалась на GPU, а среда оценки на CPU.

### A. Поиск ошибки в speaker_listener (2026-12-07)

1. **Оракул** (`sanity.SpeakerListenerOracle`, только по наблюдениям: говорящий называет номер цели по цвету,
   слушающий идёт к ориентиру по полученному символу): final_dist **0.018**, успех (< 0.075, радиус слушающего)
   **100%**, team_return −41.1 (100 эпизодов). Сценарий, канал и порядок сообщений исправны.
2. **Частичный сброс** (`test_partial_reset_keeps_other_envs`, speaker_listener и reference): сброс одной среды
   не меняет цели, позиции и наблюдения (пересчитанные сценарием) остальных сред. Замечание: TorchRL при
   частичном сбросе возвращает в TensorDict нули для не сброшенных сред (так же на исходном `simple_spread`);
   сборщик берёт их наблюдения с предыдущего шага, это не ошибка.
3. **Одна цель** (`test_speaker_color_and_reward_refer_to_same_goal`): в 64 средах на каждом шаге двух эпизодов
   (включая автосброс) цвет у говорящего = `goal_idx`, награда обеих групп = −2·dist(слушающий, этот ориентир).
4. **MAPPO на исходном сценарии VMAS** (без goals.py, 3 млн кадров, те же конфиги): кривая растёт до конца,
   максимум −143.9 на 2.94 млн, последние 10 оценок −157.0; деградации до 3 млн нет. Наш сценарий: максимум
   −162.4 (~1.5 млн), последние 10 оценок −208.5. Сравнение не чистое: в исходном сценарии цель одна на весь батч
   сред (раздел 9), т. е. задача другая. Обе версии ниже уровня «в центре» (−121).

### B. Сетка lr на spread N=3 (5.04 млн кадров, сид 0, 100 эпизодов оценки, `results/lr_sweep/`)

| lr | алгоритм | mean_min_dist | coverage | collisions | team_return | прирост за последний 1 млн | падение от максимума |
|---|---|---|---|---|---|---|---|
| 1e-4 | IPPO | 1.852 | 0.04 | 0.98 | −557.6 | +88.9 | 101.0 |
| 1e-4 | MAPPO | 1.802 | 0.03 | 2.28 | −545.3 | +32.8 | 36.1 |
| 3e-4 | IPPO | 1.570 | 0.10 | 24.30 | −519.5 | +10.4 | 4.9 |
| 3e-4 | MAPPO | 1.243 | 0.20 | 0.33 | −373.4 | +24.7 | 8.8 |
| 5e-4 | IPPO | 1.164 | 0.29 | 1.53 | −352.2 | +33.5 | 9.8 |
| 5e-4 | MAPPO | 1.221 | 0.25 | 1.25 | −368.8 | +24.3 | 13.7 |

(прирост/падение — по средней награде оценки за 10 последних точек). Запуски 3e-4 воспроизвели
результат `results/sanity` до знака (детерминизм при одинаковом сиде). Время одного запуска ~690–700 с
(7 процессов одновременно).

**Выбор: `lr = 5e-4`** для IPPO и MAPPO: оба алгоритма учатся монотонно без провалов и дают лучшие
mean_min_dist; при 1e-4 сильные колебания, при 3e-4 IPPO застревает на ≈ −520. При всех lr кривые к 5 млн
ещё растут, до эвристики (0.341) далеко.

### speaker_listener при lr = 5e-4 (5.04 млн кадров, сид 0, `results/stage3b/`)

| Алгоритм | final_dist | success | team_return |
|---|---|---|---|
| IPPO | 1.287 | 0.00 | −199.6 |
| MAPPO | 0.567 | 0.02 | −126.8 |
| в центре | 0.605 | — | −121.0 |

- Энтропия говорящего (27 действий, максимум ln 27 = 3.30): старт 3.19, к 1 млн ≈ 0.75, к 2–3 млн ≈ 0
  (IPPO 0.048, MAPPO 0.015 в конце). Слушающий (максимум ln 9 = 2.20): в конце IPPO 0.55, MAPPO 0.27.
  KL говорящего после ~1.5 млн ≈ 0; explained variance критика говорящего IPPO ≈ 0 (его наблюдение —
  только цвет цели, награда зависит от слушающего), у MAPPO ≈ 0.87. График `speaker_listener_diag.png`.
- Матрица «цель × символ» (100 эпизодов, первые 50 шагов): у обоих алгоритмов цели 0 и 2 → символ 0,
  цель 1 → символ 2, символ 1 не используется; MI = 0.965 бит из 1.58. Говорящий стал детерминированным
  раньше, чем различил все три цели (локальный оптимум после схлопывания энтропии).
- Предложение (не применено, ждёт согласия): общий `entropy_coef` 0.03 или 0.05 вместо 0.01 для обоих
  алгоритмов, проверить короткой сеткой на speaker_listener и spread.

### spread N=3, 30 млн кадров, lr = 5e-4 (сид 0, `results/stage3b/`)

Чекпоинты каждые 1.98 млн кадров (`checkpoint_interval=1980000`, `keep_checkpoints_num=20`), каждый оценён
на 100 эпизодах (`spread_checkpoints.csv`, график `spread_30M.png`). Время ~55 мин на запуск (4 процесса,
потом 2).

| кадры, млн | IPPO mean_min_dist / coverage | MAPPO mean_min_dist / coverage |
|---|---|---|
| 2 | 1.719 / 0.05 | 1.623 / 0.04 |
| 6 | 1.154 / 0.31 | 1.134 / 0.32 |
| 10 | 0.999 / 0.36 | 1.063 / 0.39 |
| 14 | 0.721 / 0.59 | 1.024 / 0.42 |
| 20 | 0.502 / 0.90 | 1.016 / 0.38 |
| 26 | 0.444 / 0.97 | 1.078 / 0.35 |
| 30 | 0.423 / 0.95 | 1.091 / 0.43 |
| эвристика | 0.341 / 1.00 | |

95% итогового уровня: IPPO — награда 17.1 млн, coverage 19.8 млн, mean_min_dist 23.8 млн;
MAPPO — награда 4.7 млн, mean_min_dist 7.9 млн, coverage 11.9 млн (плато с ~7 млн на уровне ≈ −320).
До ~10 млн кривые совпадают (общее плато ≈ −320), затем IPPO выходит из него, MAPPO нет.
GIF MAPPO: два агента стоят у ориентиров, третий уходит за край поля (локальный оптимум);
GIF IPPO: агенты у трёх разных ориентиров. Один сид — вывод о различии алгоритмов делать нельзя.

### C. Проба `entropy_coef` 0.03 / 0.05 (сид 0, `results/stage3c/`, 2026-12-07)

Одинаково для IPPO и MAPPO, остальное как в stage3b (`lr=5e-4`); 8 запусков параллельно (GPU),
speaker_listener 5.04 млн (~16.5 мин), spread N=3 30 млн (~57 мин). Оценка — `results/stage3c/analyze.py`
(100 эпизодов, сиды 10000+; `spread_checkpoints.csv`, `speaker_listener.csv`, `spread_entropy.png`).

spread N=3, mean_min_dist / coverage на 30 млн:

| entropy_coef | IPPO | MAPPO |
|---|---|---|
| 0.01 | 0.423 / 0.95 | 1.091 / 0.43 |
| 0.03 | 0.594 / 0.75 | 1.003 / 0.39 |
| 0.05 | 0.668 / 0.70 | 0.961 / 0.47 |

MAPPO при всех трёх значениях стоит на плато mean_min_dist ≈ 1.0 с ~10 млн; IPPO с ростом коэффициента
выходит из плато позже (0.05 — только после ~27 млн).

speaker_listener (финальный чекпоинт; «в центре» final_dist 0.605):

| entropy_coef | IPPO final_dist / success | MAPPO final_dist / success | MI, бит (I / M) | символов |
|---|---|---|---|---|
| 0.01 | 1.287 / 0.00 | 0.567 / 0.02 | 0.965 / 0.965 | 2 / 2 |
| 0.03 | 1.130 / 0.01 | 0.447 / 0.20 | 0.965 / 0.934 | 2 / 2 |
| 0.05 | 1.230 / 0.01 | 0.609 / 0.01 | 0.934 / 0.965 | 2 / 2 |

Вывод: рост `entropy_coef` не устраняет ни схлопывание говорящего (всегда 2 символа из 3), ни застревание
MAPPO в spread. Небольшое улучшение только у MAPPO speaker_listener при 0.03 (один сид).
Решение пользователя: `entropy_coef = 0.01`, `lr = 5e-4` остаются.

### D. Как BenchMARL 1.5.2 считает значение и преимущество MAPPO (код, 2026-12-07)

`benchmarl/algorithms/mappo.py`:
- `get_critic(group)`: если у задачи есть `state_spec` (у наших задач есть), вход критика — только `state`
  (`input_has_agent_dim=False`, `centralised=True`). При `share_param_critic: True` (наш `configs/mappo.yaml`)
  выход — **одно число V(state) на всю группу**, которое `expand_module` копирует всем `n_agents` агентам
  (`value.unsqueeze(-2).expand(..., n_agents, 1)`).
- `process_batch`: если награда задана общей (`("next","reward")`), она тоже размножается на агентов; в VMAS
  награда своя у каждого агента (`(group,"reward")`), но в spread у всех агентов одинаковая (общая награда).
- Преимущество — GAE `loss.value_estimator` (`lmbda=0.9`) по `(group,"state_value")` и `(group,"reward")`.
  Итог для spread: одинаковые награды × одинаковые V ⇒ **преимущество у всех трёх агентов одинаковое**,
  его различает только собственное действие в отношении правдоподобия PPO. У IPPO V_i(o_i) свои, и
  преимущества различаются даже при общей награде. В tag (награда хищников общая) — то же; в
  speaker_listener у групп по одному агенту, разницы нет.

**MAPPO-AS** (`src/marl/mappo_as.py`, `--algo mappo_as`): «agent-specific global state» из статьи Yu et al.
о MAPPO — вход критика агента i = `[state, o_i]` (`state` размножается по агентам, MLP с общими параметрами,
`centralised=False`, `input_has_agent_dim=True`), выход — своё V_i на агента, поэтому и преимущества свои.
Гиперпараметры — из `configs/mappo.yaml` (общие с MAPPO). Тест 7 дополнен: вход критика = state + obs,
значения агентов различаются. Использован только в пробе этапа 3d; основной MAPPO не менялся.

## 12. Открытые вопросы на следующие этапы

- Порог покрытия/успеха — выбрать на этапе 5 (кандидат для spread: радиус агента 0.15).
- `entropy_coef=0.0` по умолчанию: если на этапе 3 обучение застрянет, увеличивать одинаково для обоих.

## 13. Этапы 4, 5, 7 на VMAS (2026-12-07)

### Этап 4: канал связи spread (`src/marl/scenarios/spread_comm.py`, `src/marl/comm.py`)

Встроенная коммуникация VMAS 1.5.2 подходит, обёртка не нужна (проверено по коду):
- `Environment._set_action`: плоский индекс раскладывается по `nvec = [3, 3, dim_c]` (`flat // n`, `flat % n`),
  т. е. движение = `a // K`, символ = `a % K`; символ → one-hot в `agent.action.c`.
- `Environment.step`: `_set_action` → `scenario.env_process_action` (хук `process_action`) → `World.step`,
  в конце которого `_update_comm_state`: `state.c = action.c` (для `silent=False`). Наблюдения считаются после
  шага ⇒ символ шага t виден в наблюдении, по которому выбирается действие t+1.
- `AgentState._reset` обнуляет `c` (полный и частичный сброс).
- `SpreadCommScenario`: `World(dim_c=comm_vocab)`, агенты `silent=False`, к наблюдению добавлены `state.c`
  остальных агентов по порядку номеров (без своего), `comm_vocab = 4` по умолчанию; N=3: наблюдение 14 + 8 = 22,
  действие `Discrete(36)`.
- **`comm=none` — исходный `simple_spread`** (без канала; тот же сценарий, что в этапе 3), а не вариант с K=1.
- Абляция `comm_eval_mode` (параметр сценария, передаётся через конфиг задачи): spread learned — в
  `observation()` (`intact`/`random`/`zero`, по батчу сред, независимо для каждого получателя);
  speaker_listener и reference — в `process_action` символ каждого говорящего (`silent=False`) заменяется
  случайным до записи в `state.c` (`intact`/`random`). Тесты 4–5: `tests/test_comm.py`.

### Этап 5: метрики (`src/marl/metrics.py`)

- `EvalMetricsCallback.on_evaluation_end` (BenchMARL отдаёт список роллаутов сред `[steps]`) пишет в
  `eval_metrics.csv` строки `phase=train`; `python -m marl.evaluate --run ... --eval-comm ...` дописывает
  `phase=final` (100 эпизодов, сид батча 10000, детерминированная политика). Колонки: `frames, eval_comm, phase,
  episode, <метрики>`.
- Метрики из `("next", group, "observation")` (состояние после шага). tag: позиция хищника — `obs[2:4]`,
  жертвы — `obs[2:4]` её наблюдения; контакт — `dist < 0.075 + 0.05` (как `is_collision`). speaker_listener:
  цель — по цвету в наблюдении говорящего, расстояние — `landmark_rel` слушающего. reference: цель агента i
  знает агент 1−i (цвет в его наблюдении).
- Пороги — раздел `metrics` в `configs/tasks/*.yaml`: `cover_threshold = 0.15` (радиус агента spread),
  `success_threshold = 0.075` (радиус слушающего). Тест 6 (`tests/test_metrics.py`) сверяет с `world`.

### Этап 7: конвейер

- `configs/grid.yaml`: full = 220 запусков (бюджеты — из `configs/tasks/*.yaml`, утверждаются на этапе 8),
  smoke = N=3, сиды 0–1, 120 тыс. кадров, `results/smoke/`.
- `run_grid.py`: `spawn`, `--workers`, `--threads`, `--shard i/k` (каждый k-й запуск), пропуск готовых
  (есть `phase=final` для всех режимов), ошибки → `results/failed.csv`.
- `aggregate.py` → `summary.csv` (длинный формат: метрика, mean, std, ci95, n_seeds), `tests.csv`
  (Манн–Уитни), `learning_curves.csv` (по строкам `phase=train`, 50 точек общей сетки), `per_seed.csv`.
  `sample_efficiency` — по `team_return` (tag — `predator_return`), сглаживание окном 5 оценок.
- `plots.py` (5 графиков), `analyze_comm.py` (`comm_mi.csv`, тепловые карты).

## 14. Остановка прогонов этапа 3d (2026-12-07, ~21:10, по просьбе пользователя)

Все процессы `marl.train` из `results/stage3d/launch.sh` остановлены принудительно (компьютер нужен
пользователю). `run_info.json` ни у одного прогона нет — ни один не завершён.

| Прогон (`results/stage3d/`) | Последний кадр в логах | Последний чекпоинт | Продолжение |
|---|---|---|---|
| `spread_ippo_n3_none_s1` | 15 282 000 | 13 860 000 | с чекпоинта |
| `spread_ippo_n3_none_s2` | 15 228 000 | 13 860 000 | с чекпоинта |
| `spread_mappo_n3_none_s1` | 15 312 000 | 13 860 000 | с чекпоинта |
| `spread_mappo_n3_none_s2` | 15 288 000 | 13 860 000 | с чекпоинта |
| `spread_mappo_as_n3_none_s0` | 15 156 000 | 13 860 000 | с чекпоинта |
| `spread_mappo_as_n3_none_s1` | 15 174 000 | 13 860 000 | с чекпоинта |
| `spread_mappo_as_n3_none_s2` | 15 198 000 | 13 860 000 | с чекпоинта |
| `speaker_listener_ippo_n2_builtin_s0` | 11 934 000 | **нет** | только заново |
| `speaker_listener_mappo_n2_builtin_s0` | 12 072 000 | **нет** | только заново |

- spread запускались с `checkpoint_interval=1980000`, `keep_checkpoints_num=20`: чекпоинты каждые 1.98 млн
  кадров (последний — `checkpoint_13860000.pt`, ~0.9 МБ, в `<папка>/<эксперимент>/checkpoints/`); кадры
  13.86–15.3 млн потеряны и будут пересчитаны.
- speaker_listener запускались без `checkpoint_interval` (по умолчанию 0, только `checkpoint_at_end`), поэтому
  чекпоинтов нет; сохранились только CSV-логи до ~12 млн кадров. Продолжить нельзя — только новый запуск
  (`launch.sh`, строки speaker_listener; перед этим удалить или переименовать старые папки, иначе
  `marl.train` откажется без `--force`). Для 20 млн стоит добавить `--set checkpoint_interval=1980000`.

**Как продолжить spread** (проверено по коду BenchMARL 1.5.2, `Experiment.reload_from_file`): загружает
`config.pkl` эксперимента, ставит `restore_file`, восстанавливает веса, оптимизаторы и счётчики
(`total_frames`, `n_iters_performed`) и продолжает в той же папке до `max_n_frames` = 30 млн:

```
.venv/Scripts/python.exe -c "from benchmarl.experiment import Experiment; Experiment.reload_from_file(r'<run>/<exp>/checkpoints/checkpoint_13860000.pt').run()"
```

Оговорки: (1) строки CSV-логов BenchMARL за 13.86–15.3 млн кадров окажутся записаны дважды — при анализе
брать последнее значение для каждого кадра; (2) состояние генераторов случайных чисел сборщика после
перезапуска не совпадёт с непрерывным прогоном (результат воспроизводим не бит в бит); (3) `run_info.json`
этим способом не пишется — после завершения его нужно создать (или анализировать по логам и чекпоинтам);
(4) эти прогоны стартовали до появления `EvalMetricsCallback`, `eval_metrics.csv` у них нет — оценка
чекпоинтов как в `results/stage3c/analyze.py`. Новое ничего не запускалось.

## 15. Этап 6: демо (2026-12-07)

- `src/marl/demo.py` — CLI из раздела 11 ТЗ. Модель: `--checkpoint` (файл `.pt` или папка запуска) или
  `results/demo_models/<task>_<algo>_n<N>_<comm>/`; загрузка — `marl.evaluate.load_experiment`
  (`Experiment.reload_from_file` с `loggers=[]`, всё на CPU). Эпизоды — по одной среде (сид `--seed + e`,
  по умолчанию 20000+, не пересекается с обучением и оценкой), детерминированные действия.
  Дополнительно `--eval-comm` (абляция в демо) и `--size`.
- Отрисовка: `Figure` + `FigureCanvasAgg` без pyplot, поэтому кадры рисуются при любом бэкенде; окно —
  `FuncAnimation` в бэкенде по умолчанию (на Windows TkAgg, проверено). Цвета — из `entity.color` VMAS
  (обрезаются в [0, 1]: в speaker_listener цвет цели = цвет + 0.45 > 1). Пунктирное кольцо — цель
  (speaker_listener: цель слушающего; reference: цель агента, кольцо его цвета). Над говорящими агентами —
  текущий символ `argmax(state.c)` («-» — нет сообщения, т. е. сразу после сброса).
- GIF: `imageio.v2.mimsave(..., duration=100)` — в imageio 2.38 (плагин pillow) длительность в мс,
  проверено по `info["duration"] = 100` в сохранённом файле.
- `experiments/export_demo_models.py`: по `eval_metrics.csv` (`phase=final`, `intact`; иначе последняя
  оценка обучения) основная метрика (spread `mean_min_dist`↓, tag `catches`↑, speaker_listener и
  reference `final_dist`↓), медианный сид (при чётном числе — ближний к лучшему). Копирует только
  `config.pkl` + финальный чекпоинт (~1 МБ) и `demo_model.json`. Проверено на `results/smoke/runs`
  (во временную папку; `results/demo_models/` пока пуст — ждёт обученных моделей).
- Тесты `tests/test_demo.py` (7 шт.).

## 16. Итоги этапа 3d (2026-12-08)

Прогоны `results/stage3d/` возобновлены 2026-12-07 ~23:10 (`resume.sh`, `resume.py`: spread — с чекпоинта
13.86 млн до 30 млн; speaker_listener — заново на 20 млн, старые папки `*_stopped`), завершены к ~00:10 без
ошибок. `run_info.json` у продолженных spread нет (оговорка 3 раздела 14). Анализ — `results/stage3d/analyze.py`
(каждый чекпоинт spread на 100 эпизодах, сиды 10000+; сид 0 IPPO/MAPPO — `results/stage3b`):
`spread_checkpoints.csv`, `speaker_listener.csv`, `spread_curves.png`, `speaker_listener_curves.png`,
GIF финальных моделей — `results/stage3d/gif/` (демо `marl.demo`, сиды 20000+).

spread N=3, 30 млн, mean_min_dist / coverage (эвристика 0.341 / 1.00, случайная 1.929 / 0.05):

| Алгоритм | сид 0 | сид 1 | сид 2 |
|---|---|---|---|
| IPPO | 0.423 / 0.95 | 0.801 / 0.53 | 0.608 / 0.74 |
| MAPPO | 1.091 / 0.43 | 1.062 / 0.39 | 1.008 / 0.47 |
| MAPPO-AS | 1.019 / 0.47 | 1.063 / 0.37 | 1.064 / 0.36 |

- Все 6 прогонов MAPPO и MAPPO-AS с ~8–10 млн стоят на одном плато mean_min_dist ≈ 1.0–1.1 (награда
  оценки ≈ −320) до 30 млн. IPPO выходит из того же плато во всех трёх сидах, но в разное время
  (сид 0 ~10 млн, сид 2 ~22 млн, сид 1 ~25 млн); сиды 1–2 к 30 млн ещё не на плато.
- GIF MAPPO и MAPPO-AS: два агента у ориентиров, третий уходит за край поля (маркер ✕ на краю кадра) —
  тот же локальный оптимум, что в stage3b. **MAPPO-AS из застревания не вышел** — предлагать его основным
  MAPPO нет оснований.

speaker_listener, 20 млн, финальный чекпоинт (100 эпизодов; «в центре» 0.605 / −121.0, оракул 0.018 / −41.1):

| Алгоритм | final_dist | success | team_return | MI, бит | символов | энтропия говорящего / слушающего |
|---|---|---|---|---|---|---|
| IPPO | 0.552 | 0.05 | −124.4 | 0.827 | 2 | 0.058 / 0.462 |
| MAPPO | 0.422 | 0.43 | −103.4 | 0.965 | 2 | 0.289 / 0.378 |

- **Критерий этапа 3 для speaker_listener выполнен**: MAPPO лучше уровня «в центре» (0.422 < 0.605),
  успех 43%. Кривая MAPPO выше уровня «в центре» с ~5 млн, плато ≈ −100 с ~13 млн.
- IPPO: сильно немонотонная кривая (провал до −320 на ~11.5 млн), к 20 млн дошёл до уровня «в центре».
- Говорящий по-прежнему использует 2 символа из 3 (MAPPO: цели 0 и 2 → символ 0, цель 1 → символ 2).
  Цель, совпадающую с символом другой, слушающий различить не может — отсюда успех < 100%.

## 17. reference исключён из экспериментов (решение пользователя, 2026-12-08)

ТЗ задачу reference не требует. Из `configs/grid.yaml` убран E4: профиль full — **200 запусков** (E1 120,
E2 60, E3 20), smoke — без reference. `plots.py`: график абляции — только spread и speaker_listener.
Код задачи (`ReferenceScenario`, `make_task("reference")`, метрики, демо) и его тесты оставлены. Старые
smoke-прогоны reference в `results/smoke/runs/` остались от прежнего конвейера; в графики не попадают.

## 18. Этап 3e: последняя проверка MAPPO в spread (2026-12-08)

Также решение пользователя: speaker_listener (как и reference) исключён из сетки, графиков и отчёта
(`grid.yaml`: full = **180** запусков — spread 120 + tag 60; `plots.py` — абляция только spread;
`analyze_comm.py` — только spread learned). Код задач и тесты остаются. tag пока не запускается.

Правило решения задано пользователем заранее: вариант MAPPO «вышел из тупика», если к 12 млн
`mean_min_dist ≤ 0.8` или `coverage ≥ 0.6`.

Прогоны (`results/stage3e/`, `run.py`, `launch.sh`): spread N=3, сид 0, 12 млн, lr 5e-4, entropy 0.01,
max_steps 100, GPU, параллельно ~20 мин. Чекпоинты каждые 1.98 млн, оценка 100 эпизодов (`analyze.py`,
`checkpoints.csv`, `curves.png`, GIF — `gif/`). База — сид 0 без изменений (stage3b, ≤ 11.88 млн).

1. **Встроенная задача BenchMARL `VmasTask.SIMPLE_SPREAD`** (MAPPO; `marl.probes.builtin_spread_task`):
   без `state_spec` критик MAPPO получает конкатенацию наблюдений группы — вход 42 = 3 × 14, ровно наш
   `state`. Результат **совпал с базовым MAPPO до 4 знаков на всех чекпоинтах** (одинаковые вход критика,
   сид и порядок вычислений). Наша задача в spread эквивалентна встроенной; причина застревания не в ней.
2. **Нормировка награды** (`marl.probes.RewardNormVmasTask`): штатный `torchrl.envs.VecNormV2`
   (`in_keys=[(group, "reward")]`, `reduce_batch_dims=True`, бегущие среднее и дисперсия, decay 0.9999),
   подключён хуком BenchMARL `Task.get_env_transforms`. Проверено: средняя награда при сборе ≈ 0
   (без нормировки ≈ −5.5). В spread эпизод всегда 100 шагов, поэтому сдвиг награды на константу не меняет
   оптимальную политику.
3. **Нормировка значений критика (PopArt / ValueNorm из статьи о MAPPO) — пропущено**: в BenchMARL 1.5.2 и
   TorchRL 0.11.1 штатной нет (поиск по `benchmarl/` и `torchrl/` — нет ни PopArt, ни value normalization;
   у `ClipPPOLoss` есть только `normalize_advantage` — это нормировка преимущества, и BenchMARL жёстко
   ставит её `False`). По указанию пользователя сами не реализуем.

mean_min_dist / coverage (эвристика 0.341 / 1.00):

| кадры, млн | MAPPO база | MAPPO встроенная | MAPPO + норм. награды | IPPO база | IPPO + норм. награды |
|---|---|---|---|---|---|
| 2 | 1.624 / 0.04 | 1.624 / 0.04 | 0.582 / 0.79 | 1.719 / 0.05 | 0.591 / 0.75 |
| 4 | 1.380 / 0.15 | 1.380 / 0.15 | 0.479 / 0.95 | 1.295 / 0.19 | 0.460 / 0.96 |
| 8 | 1.043 / 0.35 | 1.043 / 0.35 | 0.464 / 0.95 | 1.037 / 0.40 | 0.450 / 0.95 |
| 12 | 1.034 / 0.45 | 1.058 / 0.44 | **0.470 / 0.93** | 0.861 / 0.39 | **0.460 / 0.95** |

(«база» на 12 млн — чекпоинт 11.88 млн.) GIF: MAPPO база/встроенная — два агента у ориентиров, третий за
краем поля; с нормировкой награды и MAPPO, и IPPO — все три агента у разных ориентиров.

**Решение по правилу: MAPPO + нормировка награды вышел из тупика** (0.470 ≤ 0.8, 0.93 ≥ 0.6) уже к ~4 млн.
IPPO с той же нормировкой не хуже, а лучше базы (0.460 против 0.861 на 12 млн). Оговорка: один сид.

Что нужно, если нормировку примут основной (не сделано, ждёт согласия):
- `VecNormV2` стоит и в оценочной среде BenchMARL (хук общий для обучения и оценки), поэтому `team_return` в
  `eval_metrics.csv` (`phase=train`), логи наград BenchMARL и `sample_efficiency` в `aggregate.py` будут в
  нормированных единицах. Итоговая оценка `marl.evaluate` и метрики по позициям (`mean_min_dist`, `coverage`,
  `collisions`) не затронуты: среда оценки создаётся без transform'ов. Надо сохранять исходную награду
  отдельным ключом или считать `team_return` колбэком заново.
- Нормировка одинакова для IPPO и MAPPO и становится частью «общего набора для MPE» (раздел 5 ТЗ).

Проверенные причины застревания MAPPO в spread (итог этапов 3b–3e): `entropy_coef` 0.01/0.03/0.05 (не
помогает); персональный вход критика `[state, o_i]` (MAPPO-AS, 3 сида — не помогает); встроенная задача
BenchMARL вместо нашей (тождественна); нормировка значений критика (нет штатно, не проверялась);
**нормировка награды — устраняет застревание**. Демо (`marl.demo`) теперь играет модели встроенной задачи
на нашей задаче с тем же сценарием.

## 19. Нормировка награды — основная для IPPO и MAPPO (решение пользователя, 2026-12-08)

- `MarlVmasTask.reward_norm = True` (все наши задачи): `get_env_transforms` →
  `RenameTransform((g, "reward") → (g, "reward_raw"), create_copy=True)` + `VecNormV2((g, "reward"),
  reduce_batch_dims=True)`. Алгоритмы учатся на нормированной награде.
- `get_reward_sum_transform` переопределён: `RewardSum` считает `(g, "episode_reward")` по `reward_raw`
  (иначе BenchMARL суммирует все ключи наград, включая копию, и падает на сопоставлении с ключами сброса).
  Логи BenchMARL `collection_*_episode_reward_*` — в исходных единицах.
- Метрики (`marl.metrics._return`) берут `reward_raw`, если он есть: `team_return`, `predator_return`,
  `prey_return` в `eval_metrics.csv` (и, значит, в `aggregate.py`, `learning_curves.csv`, `sample_efficiency`,
  графиках) — в исходных единицах. Проверено коротким обучением spread и tag: team_return −1053 → −567,
  `predator_return = 10 × catches`. `experiments/sanity.read_curve` теперь читает `eval_metrics.csv`.
- **Остаётся в нормированных единицах** только собственный лог BenchMARL `eval_reward_episode_reward_*`
  (его логгер суммирует `(g, "reward")` роллаутов оценки напрямую). В отчёте он не используется.
- Итоговая оценка `marl.evaluate` и демо создают среду без transform'ов — там награда исходная.
- `marl.probes.RawRewardVmasTask` — задача без нормировки (воспроизведение базы до 3e);
  `RewardNormVmasTask` оставлен для загрузки чекпоинтов `results/stage3e`.
- Тест `test_reward_norm_keeps_raw_reward` (`tests/test_tasks.py`). VecNormV2 выдаёт предупреждение
  «experimental» для батчевых контейнеров — это ожидаемо.
- Прежние прогоны (stage3b/3d, smoke) обучены без нормировки; полная сетка будет с ней.

## 20. Проверка масштаба перед сеткой: этапы 3f и 3g (2026-12-08 … 2026-12-12)

Конфигурация без изменений: нормировка награды (§19), lr 5e-4, entropy 0.01, `max_steps=100`, 60 сред × 100
шагов, минибатчи 9 × 2000, `train_device=cuda`, 6 процессов параллельно. Прогоны: `results/stage3f/runs`
(spread N=3 сиды 1–2, 12 млн; spread N=7 сид 0, 20 млн) и `results/stage3g/runs` (spread N=4 и N=5 сид 0,
15 млн; tag N=3 сид 0, 20 млн). Планки случайной политики и эвристики — `results/stage3g/baselines.csv` и §11.

Итоговая оценка финальной модели (100 эпизодов, `intact`, CPU, 2026-12-13, `results/pilot/build.py` на копиях
запусков — исходные папки не менялись), `mean_min_dist` / `coverage`:

| Конфигурация | IPPO | MAPPO | случайная | эвристика |
|---|---|---|---|---|
| spread N=3, сид 1 | 0.455 / 0.94 | 0.464 / 0.94 | 1.929 / 0.05 | 0.341 / 1.00 |
| spread N=3, сид 2 | 0.446 / 0.98 | 0.436 / 0.97 | | |
| spread N=4, сид 0 | 0.664 / 0.86 | 0.727 / 0.80 | 2.252 / 0.07 | 0.392 / 1.00 |
| spread N=5, сид 0 | 1.222 / 0.48 | 1.345 / 0.38 | 2.489 / 0.05 | 0.461 / 0.99 |
| spread N=7, сид 0 | 2.512 / 0.14 | 2.518 / 0.12 | 2.953 / 0.10 | 0.569 / 0.99 |

tag N=3 (сид 0): `catches` IPPO 28.6, MAPPO 26.6 (случайная политика 1.1).

Выводы:
- **N=3 и N=4 учатся** обоими алгоритмами: N=3 — плато к ~4 млн; N=4 — покрытие ≈ 0.8 к 10–15 млн.
- **N=5 и N=7 на текущей конфигурации не учатся**: N=7 — плато с ~2 млн, покрытие ≈ 0.13 (агенты только
  расходятся, избегая столкновений, к ориентирам не идут); N=5 — покрытие 0.4–0.5 к 15 млн, кривая ещё растёт.
- tag N=3 учится обоими алгоритмами, 95% прироста к ~6 млн, дальше шум ±30.
- Каждая точка — 1–2 сида; это проверка, а не сравнение алгоритмов.

Решение пользователя (2026-12-13): сетка — spread N = 2, 3, 4 (12 млн, связь `learned` только при N=3),
tag N = 2, 3, 4 хищника (10 млн, округляется до 10.02 млн), сиды 0–9, всего **140 запусков**
(`configs/grid.yaml`; бюджет кадров задаётся для каждого эксперимента). Новые методы для больших N не вводим.

Прогноз времени по замеренной скорости (6 процессов на GPU, кадров/с на запуск): spread N=3 ≈ 7 800,
N=4 ≈ 6 600, tag N=3 ≈ 3 000; N=2 и `learned` приняты как N=3, tag N=4 ≈ 2 500 (оценка). Итого ≈ 16 ч на
одном ПК или ≈ 5–5.5 ч на каждом из трёх (шарды), из них ~60% — tag.

Пилотные графики (`results/pilot/figures`, оформление `plots.py`: полосы ДИ обрезаются по допустимому диапазону
метрики, кадры — в млн, время — в часах, подпись числа сидов). stage3e в пилот не входит: у его прогонов нет
`run_info.json` и `eval_metrics.csv` (пробный скрипт), результаты — §18.

Проверка канала связи на CPU (2026-12-13, `results/commcheck/`): spread N=3 MAPPO `learned`, 120 тыс. кадров,
`train_device=cpu` — обучение и итоговая оценка `intact` / `random` / `zero` (по 100 эпизодов) проходят без
ошибок, строки `phase=final` для всех трёх режимов записаны. Числа не интерпретируются (обучение не дошло до плато).

## 21. Демо «хуже оценки» — проверка (2026-12-13)

Жалоба: демо показывало, например, spread IPPO N=4 0.25 / 1.31 (покрытие / mean_min_dist) против ≈ 0.80 / 0.73
в оценке. Причина — **один эпизод**: первый эпизод демо (сид 20000) просто трудный. Ошибки в демо нет:
- действия детерминированные (`set_exploration_type(DETERMINISTIC)`, как в оценке);
- `VecNormV2` нормирует только награду (§19), наблюдения политика получает ненормированные; демо и итоговая
  оценка создают среду без transform'ов одинаково (`make_vmas_env`), политика от этого не зависит;
- берётся финальный чекпоинт (`checkpoint_15000000.pt`), параметры задачи — из сохранённого эксперимента
  (N=4, `max_steps=100`, тот же сценарий);
- на одном и том же сиде демо-путь (`play_episode`) и путь оценки (`rollout`) дают метрики, совпадающие до
  4 знаков (тест `test_demo_path_matches_evaluation`).

На 100 эпизодах (одиночные среды, сиды 20000–20099) spread IPPO N=4: 0.759 / 0.81; батч оценки (100 сред)
с сидами 10000…50000: 0.664–0.712 / 0.80–0.86; одиночные среды с другими наборами сидов: 0.69–0.76 / 0.81–0.84.
Разница — в пределах разброса между наборами начальных расстановок.

Изменения в `marl.demo`: функция `load_demo` (общий путь загрузки); `--no-window` без `--gif` — только метрики
(без отрисовки); при `--episodes > 1` печатается среднее по эпизодам.

## 22. Этап 3h: обучаемая связь перед сеткой (2026-12-13)

spread N=3 и N=4, `comm=learned` (K=4, действие `Discrete(36)`), сид 0, 12 млн кадров, IPPO и MAPPO, GPU,
4 процесса (~28 мин); конфигурация без изменений. `results/stage3h/`: `launch.sh`, `analyze.py`,
`final_eval.csv` (итоговая оценка: 100 эпизодов, батч с сидом 10000 — одни и те же расстановки для всех
моделей), `curves.csv`/`curves.png`, GIF. Без связи — stage3f (N=3, сиды 1–2, 12 млн) и stage3g (N=4, сид 0,
**15 млн**); чекпоинты stage3e текущим классом задачи не загружаются (другой набор transform'ов).

Итоговая оценка, покрытие / доля «все покрыты» / mean_min_dist:

| | без связи | со связью intact | random | zero |
|---|---|---|---|---|
| IPPO N=3 | 0.962 / 0.90 / 0.450 (s1–2) | 0.940 / 0.86 / 0.446 | 0.947 / 0.89 / 0.468 | 0.920 / 0.78 / 0.470 |
| MAPPO N=3 | 0.957 / 0.89 / 0.450 (s1–2) | 0.937 / 0.84 / 0.467 | 0.957 / 0.88 / 0.476 | 0.907 / 0.78 / 0.488 |
| IPPO N=4 | 0.855 / 0.60 / 0.664 (15 млн) | 0.493 / 0.11 / 1.046 | 0.468 / 0.07 / 1.004 | 0.395 / 0.04 / 1.085 |
| MAPPO N=4 | 0.798 / 0.45 / 0.727 (15 млн) | 0.690 / 0.15 / 0.853 | 0.655 / 0.22 / 0.856 | 0.545 / 0.13 / 0.934 |

На 12 млн по оценке при обучении без связи N=4: покрытие IPPO 0.81, MAPPO 0.84.

Правило пользователя (покрытие со связью ≥ без связи − 0.1): N=3 выполнено для обоих алгоритмов
(−0.02); **N=4 не выполнено** (IPPO −0.36, MAPPO −0.11 против 15 млн / −0.15 против 12 млн). Со связью N=4
учится заметно медленнее, кривые на 12 млн ещё растут. Связь не помогает ни при N=3, ни при N=4. Слова
не используются содержательно: `random` не хуже `intact` (N=3 — даже выше покрытие), `zero` хуже — вероятно,
из-за входа вне распределения обучения (нулей при обучении нет), а не из-за потери информации. Один сид.

## 23. Принцип бюджетов и этап 3i (2026-12-13)

**Решение пользователя (2026-12-13), заменяет правило «одинаковый бюджет для всех N внутри задачи»:**
каждая конфигурация учится до выхода на плато; бюджет кадров может различаться между N (и между задачами),
но одинаков для IPPO и MAPPO в одной конфигурации. Плато проверяется по кривой пилотного прогона.

Этап 3i (`results/stage3i/`: `launch.sh`, `analyze.py`): сид 0, IPPO и MAPPO, 4 процесса на GPU параллельно,
конфигурация обучения без изменений (нормировка награды, lr 5e-4, entropy 0.01, `max_steps=100`,
60 сред × 100 шагов, минибатчи 9 × 2000). Изменён только интервал оценки при обучении:
`--set evaluation_interval=2004000` (334 итерации; 2 млн не кратно 6000), 100 эпизодов. Бюджет округляется
вверх до кратного интервалу: spread N=5 — 30.06 млн, speaker_listener — 20.04 млн.

Правила решения (заданы пользователем заранее):
- spread N=5: покрытие к 30 млн ≥ 0.7 у обоих алгоритмов → диапазон N = 3, 4, 5, иначе N = 2, 3, 4.
  Бюджеты: N = 2, 3, 4 — 12 млн; N=5 — точка ~95% итогового уровня по этому прогону, вверх до 2 млн.
- speaker_listener: final_dist у IPPO или MAPPO < 0.605 («слушающий в центре») и `intact` заметно лучше
  `random` → в сетку (бюджет — точка ~95%, 10 сидов), иначе — не включается.

Результаты этапа 3i (2026-12-13/14; `curves.csv`, `curves.png`, `final_eval.csv`, GIF). Время обучения при
4 процессах: spread N=5 — 4 370–4 440 с (30.06 млн, ≈ 6 800 кадров/с), speaker_listener — 2 620–2 640 с
(20.04 млн, ≈ 7 600 кадров/с). Итоговая оценка — финальный чекпоинт, 100 эпизодов, батч с сидом 10000.

spread N=5 (эвристика 0.461 / 0.99, случайная 2.489 / 0.05), финал: mean_min_dist / покрытие / «все покрыты» /
столкновения — IPPO 1.129 / 0.59 / 0.09 / 19.0; MAPPO 1.533 / 0.28 / 0.01 / 13.4. Кривая IPPO к 30 млн ещё
медленно растёт, MAPPO почти стоит с ~16 млн. **Правило: покрытие < 0.7 у обоих → диапазон N = 2, 3, 4,
бюджет 12 млн (без изменений).** Бюджет N=5 не нужен.

speaker_listener (с нормировкой награды; «в центре» 0.605), финал:

| | final_dist intact | success intact | final_dist random | success random | символов | MI, бит |
|---|---|---|---|---|---|---|
| IPPO | 0.066 | 0.83 | 0.583 | 0.09 | 3 | 1.565 |
| MAPPO | 0.039 | 0.92 | 0.608 | 0.10 | 3 | 1.565 |

Говорящий использует все 3 символа, отображение «цель → символ» взаимно однозначное у обоих алгоритмов
(MI = энтропии распределения целей, 1.565 бит — максимум). Без нормировки награды (§ 16) было 2 символа и
успех 0.05 / 0.43. **Правило: final_dist < 0.605 и intact ≫ random → speaker_listener включается в сетку**
(E3, 10 сидов, `comm=builtin`, оценка `intact`/`random`).

Точка 95% (первая точка, начиная с которой до конца держится ≥ 95% прироста от 6 тыс. кадров до итогового
уровня — среднего трёх последних точек), млн кадров, IPPO / MAPPO: final_dist 4.0 / 2.0; team_return
10.0 / 4.0; success 18.0 / 16.0 (у success IPPO кривая к 20 млн ещё растёт: 0.60 на 10 млн, 0.81 на 20 млн).
Бюджет E3 по team_return — **10 млн** (→ 10.02 млн), максимум по алгоритмам; по success было бы 18 млн.
`configs/grid.yaml`: full = **160 запусков** (spread 80, tag 60, speaker_listener 20); тест 9 обновлён.

Прогноз времени (6 процессов, GPU): прежние 140 запусков ≈ 16 ч (§ 20) + speaker_listener 20 × 10.02 млн при
≈ 6 500 кадров/с на процесс (оценка по 7 600 при 4 процессах) ≈ 1.4 ч → **≈ 17.5 ч на одном ПК, ≈ 6 ч на
каждом из трёх**. С бюджетом 18 млн для speaker_listener — ≈ 18.6 ч / ≈ 6.2 ч.
