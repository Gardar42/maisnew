"""Осмотр сред VMAS (сценарии MPE): агенты, группы, размерности и награда случайной политики.

Среды создаются так же, как во встроенных задачах BenchMARL (``VmasTask``): параметры из
``benchmarl/conf/task/vmas/*.yaml``, длина эпизода 100 шагов (как в marl.tasks),
дискретные действия, батч сред.

Запуск: ``python experiments/inspect_envs.py [--envs 100]``.
Вывод фиксируется в ``docs/dev_notes.md`` и служит эталоном для тестов.
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
from benchmarl.environments import VmasTask

MAX_STEPS = 100

# (имя, задача BenchMARL, переопределения параметров сценария)
ENV_SPECS: list[tuple[str, VmasTask, dict[str, Any]]] = [
    *[(f"spread N={n}", VmasTask.SIMPLE_SPREAD, {"n_agents": n}) for n in (3, 5, 7)],
    *[(f"tag N={n}", VmasTask.SIMPLE_TAG, {"num_adversaries": n}) for n in (3, 5, 7)],
    ("speaker_listener", VmasTask.SIMPLE_SPEAKER_LISTENER, {}),
    ("reference", VmasTask.SIMPLE_REFERENCE, {}),
]


def describe(name: str, vmas_task: VmasTask, overrides: dict[str, Any], n_envs: int) -> None:
    """Печатает описание одной среды и награду случайной политики по батчу из ``n_envs`` сред."""
    task = vmas_task.get_task()  # параметры по умолчанию из yaml BenchMARL
    task.config.update(overrides, max_steps=MAX_STEPS)
    env = task.get_env_fun(num_envs=n_envs, continuous_actions=False, seed=0, device="cpu")()
    print(f"=== {name}  (сценарий {vmas_task.name.lower()}, параметры {task.config})")
    state_dim = 0
    for group, agents in task.group_map(env).items():
        obs = env.observation_spec[group, "observation"].shape[-1]
        n_act = env.full_action_spec[group, "action"].space.n
        state_dim += obs * len(agents)
        print(f"  группа {group:<9} агенты {agents}  obs={obs}  act=Discrete({n_act})")
    print(f"  сумма наблюдений всех агентов (кандидат в state): {state_dim}")

    torch.manual_seed(0)
    td = env.rollout(max_steps=MAX_STEPS)  # случайные действия
    print(f"  rollout: батч {tuple(td.batch_size)} (среды × шаги)")
    for group, agents in task.group_map(env).items():
        ret = td["next", group, "reward"].sum(dim=1).squeeze(-1)  # [envs, agents]
        per_agent = ", ".join(f"{a}={ret[:, i].mean():.2f}" for i, a in enumerate(agents))
        print(f"  награда случайной политики за эпизод (среднее по {n_envs} средам): {per_agent}")
    scenario = env._env.scenario
    world = scenario.world
    if hasattr(world.agents[0], "goal_b") and world.agents[0].goal_b is not None:
        goals = {a.name: a.goal_b.name for a in world.agents if a.goal_b is not None}
        print(f"  цели после сброса (одни на весь батч из {n_envs} сред): {goals}")
    radii = {
        e.name: round(float(e.shape.radius), 3) for e in world.agents[:1] + world.landmarks[:1]
    }
    print(f"  радиусы (первый агент / первый ориентир): {radii}")
    print()


def main() -> None:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--envs", type=int, default=100, help="сред в батче")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name, vmas_task, overrides in ENV_SPECS:
        describe(name, vmas_task, overrides, args.envs)


if __name__ == "__main__":
    main()
