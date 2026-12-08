"""Загрузка наших YAML-конфигов и сборка объектов конфигурации BenchMARL.

Все параметры обучения берутся из ``configs/``: ``experiment.yaml`` (общий для IPPO и
MAPPO), ``ippo.yaml``/``mappo.yaml``, ``model.yaml`` и ``tasks/<task>.yaml``.
Из командной строки можно переопределить отдельные значения, не меняя код.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml
from benchmarl.algorithms import IppoConfig, MappoConfig
from benchmarl.algorithms.common import AlgorithmConfig
from benchmarl.experiment import ExperimentConfig
from benchmarl.models.common import parse_model_config
from benchmarl.models.mlp import MlpConfig

from marl.mappo_as import MappoAsConfig
from marl.tasks import TASK_NAMES, TWO_AGENT_TASKS, MarlVmasTask, make_task
from marl.utils import CONFIG_DIR, make_run_id

ALGORITHMS: dict[str, type[AlgorithmConfig]] = {
    "ippo": IppoConfig,
    "mappo": MappoConfig,
    "mappo_as": MappoAsConfig,  # MAPPO с агент-специфичным входом критика (marl.mappo_as)
}
# YAML алгоритма: mappo_as использует те же гиперпараметры, что и mappo.
ALGO_YAML: dict[str, str] = {"ippo": "ippo", "mappo": "mappo", "mappo_as": "mappo"}
COMM_MODES: dict[str, tuple[str, ...]] = {
    "spread": ("none", "learned"),
    "tag": ("none",),
    "speaker_listener": ("builtin",),
    "reference": ("builtin",),
}


@dataclass(frozen=True)
class RunSpec:
    """Описание одного запуска обучения.

    Attributes:
        task: имя задачи.
        algo: ``ippo`` или ``mappo``.
        n: число агентов (spread), хищников (tag) или 2.
        comm: режим связи.
        seed: сид.
        frames: запрошенный бюджет кадров (до округления, см. ``build_experiment_config``).
        env: параметры среды для ``make_task``.
    """

    task: str
    algo: str
    n: int
    comm: str
    seed: int
    frames: int
    env: dict[str, Any]

    @property
    def run_id(self) -> str:
        """Идентификатор запуска."""
        return make_run_id(self.task, self.algo, self.n, self.comm, self.seed)


def load_yaml(path: Path) -> dict[str, Any]:
    """Читает YAML-файл (UTF-8) в словарь, отбрасывая ключ Hydra ``defaults``.

    Свои ``get_from_yaml`` BenchMARL не используем: они открывают файл в кодировке
    системы (cp1251 на Windows) и падают на русских комментариях.
    """
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data.pop("defaults", None)
    return data


def parse_overrides(items: list[str] | None) -> dict[str, Any]:
    """Разбирает переопределения вида ``key=value``; значение читается как YAML.

    Args:
        items: список строк ``key=value`` (например, ``["lr=0.0003", "algo.entropy_coef=0.01"]``).

    Returns:
        Словарь ``key -> value``.
    """
    result: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Ожидается key=value, получено {item!r}")
        key, value = item.split("=", 1)
        result[key.strip()] = yaml.safe_load(value)
    return result


def _round_frames(frames: int, interval: int) -> int:
    """Округляет бюджет кадров вверх до кратного интервалу оценки."""
    return int(math.ceil(frames / interval) * interval)


def build_run_spec(
    task: str,
    algo: str,
    seed: int,
    n: int | None = None,
    comm: str | None = None,
    frames: int | None = None,
    config_dir: Path = CONFIG_DIR,
) -> RunSpec:
    """Собирает ``RunSpec`` из ``configs/tasks/<task>.yaml`` и аргументов.

    Args:
        task: имя задачи.
        algo: алгоритм.
        seed: сид.
        n: число агентов; ``None`` — из YAML; для задач с 2 агентами игнорируется.
        comm: режим связи; ``None`` — из YAML.
        frames: бюджет кадров; ``None`` — из YAML.
        config_dir: папка конфигов.

    Returns:
        Описание запуска.
    """
    if task not in TASK_NAMES:
        raise ValueError(f"Неизвестная задача {task!r}, ожидается одна из {TASK_NAMES}")
    if algo not in ALGORITHMS:
        raise ValueError(f"Неизвестный алгоритм {algo!r}, ожидается один из {list(ALGORITHMS)}")
    task_cfg = load_yaml(Path(config_dir) / "tasks" / f"{task}.yaml")
    env = dict(task_cfg.get("env", {}))
    if task in TWO_AGENT_TASKS:
        n_value = 2
    else:
        if n is not None:
            env["n"] = int(n)
        n_value = int(env["n"])
    comm = comm or task_cfg.get("comm", "none")
    if comm not in COMM_MODES[task]:
        raise ValueError(f"Для {task} режим связи {comm!r} недопустим: {COMM_MODES[task]}")
    budget = int(frames if frames is not None else task_cfg["frames"])
    return RunSpec(task, algo, n_value, comm, int(seed), budget, env)


def load_thresholds(task: str, config_dir: Path = CONFIG_DIR) -> dict[str, float]:
    """Пороги метрик задачи из раздела ``metrics`` в ``configs/tasks/<task>.yaml``."""
    cfg = load_yaml(Path(config_dir) / "tasks" / f"{task}.yaml")
    return {k: float(v) for k, v in (cfg.get("metrics") or {}).items()}


def _apply(obj: Any, overrides: dict[str, Any], what: str) -> Any:
    """Возвращает копию dataclass-конфига с переопределёнными полями (с проверкой имён)."""
    names = {f.name for f in dataclasses.fields(obj)}
    unknown = set(overrides) - names
    if unknown:
        raise ValueError(f"Неизвестные параметры {what}: {sorted(unknown)}")
    return dataclasses.replace(obj, **overrides)


def build_experiment_config(
    spec: RunSpec,
    save_folder: Path,
    overrides: dict[str, Any] | None = None,
    config_dir: Path = CONFIG_DIR,
) -> ExperimentConfig:
    """Собирает ``ExperimentConfig`` BenchMARL из ``configs/experiment.yaml``.

    Args:
        spec: описание запуска (берётся бюджет кадров).
        save_folder: папка, куда BenchMARL пишет эксперимент (создаётся).
        overrides: переопределения полей ``ExperimentConfig`` (без префикса ``algo.``).
        config_dir: папка конфигов.

    Бюджет кадров округляется вверх до кратного ``evaluation_interval``, чтобы
    последняя оценка пришлась на конец обучения.

    Returns:
        Конфигурация эксперимента.
    """
    cfg = ExperimentConfig(**load_yaml(Path(config_dir) / "experiment.yaml"))
    cfg = _apply(cfg, overrides or {}, "эксперимента")
    cfg = _fallback_to_cpu(cfg)
    Path(save_folder).mkdir(parents=True, exist_ok=True)
    frames = _round_frames(spec.frames, int(cfg.evaluation_interval))
    return dataclasses.replace(
        cfg, max_n_frames=frames, max_n_iters=None, save_folder=str(save_folder)
    )


def _fallback_to_cpu(cfg: ExperimentConfig) -> ExperimentConfig:
    """Заменяет устройства ``cuda`` на ``cpu``, если GPU недоступен (с предупреждением)."""
    if torch.cuda.is_available():
        return cfg
    fields = ("sampling_device", "train_device", "buffer_device")
    changed = {f: "cpu" for f in fields if str(getattr(cfg, f)).startswith("cuda")}
    if changed:
        warnings.warn(f"CUDA недоступна, используется CPU: {sorted(changed)}", stacklevel=3)
    return dataclasses.replace(cfg, **changed)


def build_algorithm_config(
    algo: str, overrides: dict[str, Any] | None = None, config_dir: Path = CONFIG_DIR
) -> AlgorithmConfig:
    """Загружает конфиг алгоритма из ``configs/<algo>.yaml`` с переопределениями.

    ``mappo_as`` читает ``configs/mappo.yaml``: гиперпараметры общие с MAPPO.
    """
    cfg = ALGORITHMS[algo](**load_yaml(Path(config_dir) / f"{ALGO_YAML[algo]}.yaml"))
    return _apply(cfg, overrides or {}, "алгоритма")


def build_model_config(config_dir: Path = CONFIG_DIR) -> MlpConfig:
    """Загружает конфиг MLP (одинаковый для актора и критика обоих алгоритмов)."""
    return MlpConfig(**parse_model_config(load_yaml(Path(config_dir) / "model.yaml")))


def build_task(spec: RunSpec) -> MarlVmasTask:
    """Создаёт задачу BenchMARL по описанию запуска."""
    env = {k: v for k, v in spec.env.items() if k != "n"}
    n = spec.env.get("n") if spec.task not in TWO_AGENT_TASKS else None
    return make_task(spec.task, n=n, comm=spec.comm, **env)


def split_overrides(overrides: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Делит переопределения на эксперимент и алгоритм (ключи с префиксом ``algo.``)."""
    exp = {k: v for k, v in overrides.items() if not k.startswith("algo.")}
    algo = {k[len("algo.") :]: v for k, v in overrides.items() if k.startswith("algo.")}
    return exp, algo
