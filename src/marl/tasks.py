"""Задачи BenchMARL на базе VMAS (векторизованные сценарии MPE).

Основа — встроенный класс ``VmasClass`` BenchMARL. Своё здесь только то, чего в нём нет:

* **глобальное состояние** ``state`` для критика MAPPO — конкатенация наблюдений всех
  агентов всех групп. Встроенные задачи VMAS его не отдают, и тогда критик MAPPO
  централизован только внутри группы (говорящий не видит слушающего, хищники — жертву);
* **длина эпизода** 100 шагов (как в BenchMARL для VMAS) и параметр ``n``;
* **сценарии с целью для каждой среды** в speaker_listener и reference (``marl.scenarios``);
* **обучаемый канал связи** в spread (``comm="learned"``: ``SpreadCommScenario``) и режим
  абляции ``comm_eval_mode`` для spread со связью, speaker_listener и reference.

Пример::

    task = make_task("spread", n=5)
    experiment = Experiment(task=task, ...)
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import torch
from benchmarl.environments import VmasTask
from benchmarl.environments.vmas.common import VmasClass
from tensordict import TensorDictBase
from torchrl.data import Composite, Unbounded
from torchrl.envs import (
    EnvBase,
    RenameTransform,
    RewardSum,
    Transform,
    TransformedEnv,
    VecNormV2,
    VmasEnv,
)

from marl.comm import BUILTIN_EVAL_MODES, COMM_EVAL_MODES, DEFAULT_VOCAB, check_mode
from marl.scenarios import ReferenceScenario, SpeakerListenerScenario, SpreadCommScenario

TASK_NAMES: tuple[str, ...] = ("spread", "tag", "speaker_listener", "reference")
TWO_AGENT_TASKS: frozenset[str] = frozenset({"speaker_listener", "reference"})
RAW_REWARD_KEY = "reward_raw"  # исходная награда группы до нормировки (для метрик и графиков)
MAX_STEPS: int = 100  # как в BenchMARL для VMAS; при 25 агенты не успевают дойти

# Встроенная задача BenchMARL (источник параметров по умолчанию) и параметр сценария для N.
_VMAS_TASKS: dict[str, VmasTask] = {
    "spread": VmasTask.SIMPLE_SPREAD,
    "tag": VmasTask.SIMPLE_TAG,
    "speaker_listener": VmasTask.SIMPLE_SPEAKER_LISTENER,
    "reference": VmasTask.SIMPLE_REFERENCE,
}
_N_PARAM: dict[str, str] = {"spread": "n_agents", "tag": "num_adversaries"}


def _scenario(task: str, config: dict[str, Any]) -> Any:
    """Возвращает сценарий VMAS: имя встроенного или экземпляр нашего."""
    if task == "spread" and "comm_vocab" in config:
        return SpreadCommScenario()
    if task == "speaker_listener":
        return SpeakerListenerScenario()
    if task == "reference":
        return ReferenceScenario()
    return _VMAS_TASKS[task].name.lower()


class GlobalStateTransform(Transform):
    """Добавляет ключ ``state`` — конкатенацию наблюдений всех агентов всех групп.

    Порядок: группы в порядке ``group_map``, агенты внутри группы по порядку.

    Args:
        group_map: разбиение агентов на группы.
    """

    def __init__(self, group_map: dict[str, list[str]]) -> None:
        """Создаёт преобразование для заданных групп."""
        self.groups = list(group_map)
        super().__init__(in_keys=[(g, "observation") for g in self.groups], out_keys=["state"])

    def _state(self, td: TensorDictBase) -> torch.Tensor:
        obs = [td.get((g, "observation")).flatten(-2, -1) for g in self.groups]
        return torch.cat(obs, dim=-1)

    def _call(self, next_tensordict: TensorDictBase) -> TensorDictBase:
        next_tensordict.set("state", self._state(next_tensordict))
        return next_tensordict

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        """Добавляет спецификацию ``state`` с размером, равным сумме наблюдений."""
        dim = sum(observation_spec[g, "observation"].shape[-2:].numel() for g in self.groups)
        observation_spec["state"] = Unbounded(
            shape=(*observation_spec.shape, dim),
            device=observation_spec.device,
            dtype=torch.float32,
        )
        return observation_spec


def make_vmas_env(
    task: str,
    config: dict[str, Any],
    num_envs: int,
    seed: int | None = None,
    device: str = "cpu",
) -> EnvBase:
    """Создаёт батч сред VMAS для задачи с ключом ``state``.

    Args:
        task: имя задачи из ``TASK_NAMES``.
        config: параметры сценария VMAS (включая ``max_steps``).
        num_envs: число сред в батче.
        seed: сид.
        device: устройство симуляции.

    Returns:
        ``TransformedEnv(VmasEnv, GlobalStateTransform)``.
    """
    env = VmasEnv(
        scenario=_scenario(task, config),
        num_envs=num_envs,
        continuous_actions=False,
        seed=seed,
        device=device,
        categorical_actions=True,
        clamp_actions=True,
        **config,
    )
    return TransformedEnv(env, GlobalStateTransform(env.group_map))


class MarlVmasTask(VmasClass):
    """Задача BenchMARL на VMAS с глобальным состоянием.

    Имя (``name``) — ``"SPREAD"``, ``"TAG"`` и т. д., параметры сценария — в ``config``.

    Награда нормируется по бегущей статистике (``reward_norm``, общий набор для IPPO и MAPPO,
    этап 3e, ``docs/dev_notes.md``, разделы 18–19); исходная награда сохраняется в
    ``(group, RAW_REWARD_KEY)``.
    """

    reward_norm: bool = True

    @property
    def task(self) -> str:
        """Имя задачи в нижнем регистре (``spread``, ``tag``, ...)."""
        return self.name.lower()

    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: int | None,
        device: Any,
    ) -> Callable[[], EnvBase]:
        """Возвращает фабрику батча сред (вызывается BenchMARL)."""
        return functools.partial(
            make_vmas_env, self.task, dict(self.config), num_envs, seed, str(device)
        )

    def get_env_transforms(self, env: EnvBase) -> list[Transform]:
        """Копия исходной награды и нормировка ``(group, "reward")`` (``VecNormV2``).

        BenchMARL применяет эти transform'ы к средам обучения и оценки; алгоритм учится на
        нормированной награде, метрики (``team_return``) берут исходную из ``RAW_REWARD_KEY``.
        Статистика — по агентам, среды батча усредняются (``reduce_batch_dims``).
        """
        if not self.reward_norm:
            return []
        groups = list(self.group_map(env))
        rewards = [(g, "reward") for g in groups]
        raw = [(g, RAW_REWARD_KEY) for g in groups]
        return [
            RenameTransform(rewards, raw, create_copy=True),
            VecNormV2(in_keys=rewards, reduce_batch_dims=True),
        ]

    def get_reward_sum_transform(self, env: EnvBase) -> Transform:
        """Награда за эпизод (``(group, "episode_reward")``) — по исходной награде.

        Иначе ``RewardSum`` BenchMARL берёт все ключи наград среды, включая копию исходной, и
        не сопоставляет их с ключами сброса. Логи наград за эпизод остаются в исходных единицах.
        """
        if not self.reward_norm:
            return super().get_reward_sum_transform(env)
        groups = list(self.group_map(env))
        reset_keys = ["_reset"] * len(groups) if "_reset" in env.reset_keys else env.reset_keys
        return RewardSum(
            in_keys=[(g, RAW_REWARD_KEY) for g in groups],
            out_keys=[(g, "episode_reward") for g in groups],
            reset_keys=reset_keys,
        )

    def supports_continuous_actions(self) -> bool:
        """Непрерывные действия не используем (раздел 2 ТЗ)."""
        return False

    def has_render(self, env: EnvBase) -> bool:
        """Встроенный рендер VMAS не работает на Python 3.13/Windows; демо рисует само."""
        return False

    def state_spec(self, env: EnvBase) -> Composite:
        """Глобальное состояние для критика MAPPO."""
        return Composite({"state": env.full_observation_spec_unbatched["state"].clone()})

    def observation_spec(self, env: EnvBase) -> Composite:
        """Наблюдения групп без ``state``."""
        spec = super().observation_spec(env)
        del spec["state"]
        return spec

    def info_spec(self, env: EnvBase) -> Composite | None:
        """Информация групп без ``state``."""
        spec = super().info_spec(env)
        if spec is not None and "state" in spec.keys():
            del spec["state"]
        return spec


def make_task(
    task: str,
    n: int | None = None,
    comm: str | None = None,
    comm_eval_mode: str = "intact",
    **overrides: Any,
) -> MarlVmasTask:
    """Собирает задачу BenchMARL по имени, числу агентов и переопределениям параметров.

    Параметры по умолчанию — из ``benchmarl/conf/task/vmas/<scenario>.yaml``, плюс
    ``max_steps=100``. Для ``speaker_listener`` и ``reference`` число агентов всегда 2,
    поэтому ``n`` игнорируется с предупреждением.

    Args:
        task: имя задачи из ``TASK_NAMES``.
        n: число агентов (spread) или хищников (tag); ``None`` — значение по умолчанию (3).
        comm: режим связи spread: ``none`` (исходный ``simple_spread``) или ``learned``
            (``SpreadCommScenario``, словарь ``comm_vocab``, по умолчанию 4).
        comm_eval_mode: абляция при оценке: spread learned — ``intact``/``random``/``zero``,
            speaker_listener и reference — ``intact``/``random``.
        **overrides: прочие параметры сценария (имена — как в конфигах BenchMARL для VMAS).

    Returns:
        Экземпляр ``MarlVmasTask``.
    """
    if task not in _VMAS_TASKS:
        raise ValueError(f"Неизвестная задача {task!r}, ожидается одна из {TASK_NAMES}")
    config = dict(_VMAS_TASKS[task].get_task().config, max_steps=MAX_STEPS)
    if task in TWO_AGENT_TASKS:
        if n is not None:
            warnings.warn(
                f"Задача {task} всегда с 2 агентами, параметр n={n} игнорируется",
                stacklevel=2,
            )
    elif n is not None:
        if n < 1:
            raise ValueError(f"n должно быть >= 1, получено {n}")
        config[_N_PARAM[task]] = int(n)
    if task == "spread" and comm == "learned":
        config["comm_vocab"] = DEFAULT_VOCAB
        config["comm_eval_mode"] = check_mode(comm_eval_mode, COMM_EVAL_MODES)
    elif task in TWO_AGENT_TASKS:
        config["comm_eval_mode"] = check_mode(comm_eval_mode, BUILTIN_EVAL_MODES)
    elif comm_eval_mode != "intact":
        raise ValueError(f"У задачи {task} без связи нет абляции ({comm_eval_mode!r})")
    unknown = set(overrides) - set(config)
    if unknown:
        raise ValueError(f"Неизвестные параметры задачи {task}: {sorted(unknown)}")
    config.update(overrides)
    return MarlVmasTask(name=task.upper(), config=config)


def n_agents_of(task: MarlVmasTask) -> int:
    """Число агентов (spread) или хищников (tag); 2 для задач с двумя агентами."""
    return int(task.config[_N_PARAM[task.task]]) if task.task in _N_PARAM else 2
