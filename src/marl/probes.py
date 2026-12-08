"""Пробы этапа 3e (spread N=3): варианты задачи для последней проверки застревания MAPPO.

* ``builtin_spread_task`` — встроенная задача BenchMARL ``VmasTask.SIMPLE_SPREAD`` без нашего
  ``state``: критик MAPPO получает конкатенацию наблюдений группы (так BenchMARL делает сам, если
  у задачи нет ``state_spec``).
* ``RewardNormVmasTask`` — наша задача с нормировкой награды. После этапа 3e нормировка стала
  основной (``MarlVmasTask.reward_norm = True``), класс оставлен, чтобы загружались чекпоинты
  ``results/stage3e``.
* ``RawRewardVmasTask`` — наша задача без нормировки (как до этапа 3e), для воспроизведения базы.

Нормировки значений критика (PopArt / ValueNorm из статьи о MAPPO) в BenchMARL 1.5.2 и
TorchRL 0.11.1 нет (``docs/dev_notes.md``, раздел 18).
"""

from __future__ import annotations

from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.common import VmasClass

from marl.tasks import MAX_STEPS, MarlVmasTask, make_task


def builtin_spread_task(n: int = 3) -> VmasClass:
    """Встроенная задача BenchMARL ``SIMPLE_SPREAD`` (``max_steps=100``, ``n_agents=n``)."""
    task = VmasTask.SIMPLE_SPREAD.get_from_yaml()
    task.config.update(max_steps=MAX_STEPS, n_agents=n)
    return task


class RewardNormVmasTask(MarlVmasTask):
    """Наша задача с нормировкой награды (теперь совпадает с ``MarlVmasTask``)."""


class RawRewardVmasTask(MarlVmasTask):
    """Наша задача без нормировки награды (поведение до этапа 3e)."""

    reward_norm = False


def reward_norm_task(name: str, **kwargs) -> RewardNormVmasTask:
    """Задача ``make_task(name, ...)`` с нормировкой награды."""
    task = make_task(name, **kwargs)
    return RewardNormVmasTask(name=task.name, config=task.config)
