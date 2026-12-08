"""Общие утилиты: пути проекта, идентификатор запуска, поиск чекпоинтов и логов BenchMARL."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
CONFIG_DIR: Path = PROJECT_ROOT / "configs"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
RUNS_DIR: Path = RESULTS_DIR / "runs"
DEMO_MODELS_DIR: Path = RESULTS_DIR / "demo_models"


def make_run_id(task: str, algo: str, n: int, comm: str, seed: int) -> str:
    """Формирует идентификатор запуска ``{task}_{algo}_n{N}_{comm}_s{seed}``.

    Args:
        task: имя задачи.
        algo: алгоритм (``ippo``/``mappo``).
        n: число агентов (spread) или хищников (tag), 2 для задач с двумя агентами.
        comm: режим связи (``none``/``learned``/``builtin``).
        seed: сид.

    Returns:
        Строка идентификатора.
    """
    return f"{make_config_id(task, algo, n, comm)}_s{seed}"


def make_config_id(task: str, algo: str, n: int, comm: str) -> str:
    """Идентификатор конфигурации без сида ``{task}_{algo}_n{N}_{comm}`` (папка демо-модели)."""
    return f"{task}_{algo}_n{n}_{comm}"


def find_benchmarl_folder(run_dir: Path) -> Path:
    """Находит папку эксперимента BenchMARL внутри ``run_dir`` (по файлу ``config.pkl``).

    Args:
        run_dir: папка запуска ``results/runs/<run_id>``.

    Returns:
        Путь к папке эксперимента.

    Raises:
        FileNotFoundError: если эксперимента нет или их несколько.
    """
    found = sorted(p.parent for p in Path(run_dir).glob("*/config.pkl"))
    if len(found) != 1:
        raise FileNotFoundError(f"В {run_dir} ожидается ровно один эксперимент BenchMARL: {found}")
    return found[0]


def find_checkpoint(run_dir: Path) -> Path:
    """Возвращает финальный чекпоинт запуска (с наибольшим числом кадров).

    Args:
        run_dir: папка запуска.

    Returns:
        Путь к файлу ``checkpoint_<frames>.pt``.
    """
    ckpts = list((find_benchmarl_folder(run_dir) / "checkpoints").glob("checkpoint_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"В {run_dir} нет чекпоинтов")
    return max(ckpts, key=lambda p: int(p.stem.split("_")[-1]))


def scalars_dir(run_dir: Path) -> Path:
    """Возвращает папку CSV-логов BenchMARL (``<exp>/<exp>/scalars``)."""
    exp = find_benchmarl_folder(run_dir)
    return exp / exp.name / "scalars"
