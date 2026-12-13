"""Визуализация обученных агентов: окно с анимацией и GIF (своя отрисовка matplotlib).

Встроенный рендер VMAS (pyglet 1.5.27) не работает на Python 3.13/Windows, поэтому кадры
рисуются здесь по позициям и радиусам из ``world`` сценария (среда 0 батча)::

    python -m marl.demo --task spread --algo mappo --n 5 --comm learned \
        [--episodes 3] [--gif results/videos/x.gif] [--no-window] [--show-messages]

Метрики одного эпизода сильно зависят от начальной расстановки; сравнивать демо с итоговой
оценкой можно только по многим эпизодам (``--episodes 100 --no-window`` печатает среднее).

Модель берётся из ``results/demo_models/<task>_<algo>_n<N>_<comm>/``
(``experiments/export_demo_models.py``) или из ``--checkpoint``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from marl.utils import DEMO_MODELS_DIR, find_checkpoint, make_config_id

AGENT_COLOR = "#3b5bdb"
ADVERSARY_COLOR = "#e03131"
LANDMARK_COLOR = "#495057"
GIF_FPS = 10
ARENA = 1.6  # половина стороны видимой области (агенты VMAS MPE стартуют в [-1, 1])


def _rgb(entity: Any, env_index: int) -> tuple[float, float, float] | None:
    """Цвет сущности VMAS (кортеж ``Color`` или тензор ``[3]`` / ``[batch, 3]``)."""
    color = getattr(entity, "color", None)
    if color is None:
        return None
    if isinstance(color, torch.Tensor):
        color = color[env_index] if color.dim() > 1 else color
        color = color.tolist()
    return tuple(min(max(float(c), 0.0), 1.0) for c in color[:3])  # VMAS бывает > 1


def _fallback_color(entity: Any, is_agent: bool) -> str:
    if not is_agent:
        return LANDMARK_COLOR
    return ADVERSARY_COLOR if getattr(entity, "adversary", False) else AGENT_COLOR


def _goal_rings(scenario: Any, world: Any, env_index: int) -> list[tuple[Any, Any]]:
    """Пары (целевой ориентир, агент, которому он цель) для speaker_listener и reference."""
    goal_idx = getattr(scenario, "goal_idx", None)
    if goal_idx is None:
        return []
    goals = goal_idx[env_index]
    if goals.dim() == 0:  # speaker_listener: цель слушающего (агент 1)
        return [(world.landmarks[int(goals)], world.agents[1])]
    # reference: агент i знает цель goal_idx[i] агента 1 - i
    return [(world.landmarks[int(goals[1 - j])], agent) for j, agent in enumerate(world.agents)]


def message_symbols(world: Any, env_index: int = 0) -> dict[int, int | None]:
    """Текущие символы говорящих агентов: ``номер агента -> символ`` (``None`` — нет сообщения)."""
    result: dict[int, int | None] = {}
    for i, agent in enumerate(world.agents):
        if agent.silent or agent.state.c is None:
            continue
        c = agent.state.c[env_index]
        result[i] = int(c.argmax()) if bool(c.abs().sum() > 0) else None
    return result


def render_frame(
    world: Any,
    env_index: int = 0,
    title: str = "",
    size: int = 400,
    scenario: Any = None,
    messages: dict[int, int | None] | None = None,
) -> np.ndarray:
    """Рисует один кадр среды ``env_index`` батча VMAS.

    Args:
        world: объект ``World`` сценария VMAS.
        env_index: индекс среды в батче.
        title: подпись кадра.
        size: размер кадра в пикселях.
        scenario: сценарий (для колец вокруг целей в speaker_listener и reference).
        messages: символы сообщений агентов (подписываются над агентами).

    Returns:
        Кадр RGB ``[size, size, 3]`` (uint8).
    """
    dpi = 100
    fig = Figure(figsize=(size / dpi, size / dpi), dpi=dpi)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_subplot()
    for is_agent, entities in ((False, world.landmarks), (True, world.agents)):
        for i, e in enumerate(entities):
            x, y = e.state.pos[env_index].tolist()
            color = _rgb(e, env_index) or _fallback_color(e, is_agent)
            r = float(e.shape.radius)
            ax.add_patch(Circle((x, y), r, color=color, alpha=0.85, zorder=2 if is_agent else 1))
            if not is_agent:
                continue
            if max(abs(x), abs(y)) > ARENA - 0.05:  # агент за краем поля: маркер на краю
                edge = ARENA - 0.08
                x, y = min(max(x, -edge), edge), min(max(y, -edge), edge)
                ax.plot(x, y, marker="X", ms=9, color=color, zorder=3)
                ax.text(x, y - 0.13, f"{i}↗", ha="center", fontsize=7, zorder=3)
                continue
            ax.text(x, y, str(i), ha="center", va="center", fontsize=7, color="white",
                    zorder=3, clip_on=True)  # fmt: skip
            if messages and messages.get(i) is not None:
                ax.text(x, y + r + 0.06, f"«{messages[i]}»", ha="center", fontsize=8,
                        zorder=3, clip_on=True)  # fmt: skip
    if scenario is not None:
        for landmark, agent in _goal_rings(scenario, world, env_index):
            x, y = landmark.state.pos[env_index].tolist()
            color = _rgb(agent, env_index) or AGENT_COLOR
            r = float(landmark.shape.radius) + 0.04
            ring = Circle((x, y), r, fill=False, ls="--", lw=1.5, color=color, zorder=1)
            ax.add_patch(ring)
    ax.set_xlim(-ARENA, ARENA)
    ax.set_ylim(-ARENA, ARENA)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=min(9, 9 * size / 400 + 1))
    fig.tight_layout()
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def resolve_model(args: argparse.Namespace) -> Path | None:
    """Чекпоинт для демо: ``--checkpoint`` (файл .pt или папка запуска) или модель из demo_models.

    Returns:
        Путь к чекпоинту или ``None``, если модели нет.
    """
    if args.checkpoint is not None:
        path = Path(args.checkpoint)
        return path if path.suffix == ".pt" else find_checkpoint(path)
    model_dir = DEMO_MODELS_DIR / args.config_id
    try:
        return find_checkpoint(model_dir)
    except FileNotFoundError:
        return None


def play_episode(
    exp: Any, task: Any, seed: int, size: int, label: str, render: bool = True
) -> tuple[list, dict, list]:
    """Прогоняет один эпизод детерминированной политикой и рисует кадры.

    Args:
        exp: эксперимент BenchMARL с загруженными весами.
        task: задача (с нужным режимом абляции).
        seed: сид среды.
        size: размер кадра.
        label: подпись в заголовке кадров.
        render: рисовать кадры (``False`` — только метрики, для проверки на многих эпизодах).

    Returns:
        Кадры, метрики эпизода (числа), символы сообщений по шагам.
    """
    from torchrl.envs.utils import ExplorationType, set_exploration_type, step_mdp

    from marl.config import load_thresholds
    from marl.evaluate import scenario_of
    from marl.metrics import episode_metrics
    from marl.tasks import make_vmas_env

    env = make_vmas_env(task.task, dict(task.config), num_envs=1, seed=seed)
    sc = scenario_of(env)
    steps, messages = [], []
    with torch.no_grad(), set_exploration_type(ExplorationType.DETERMINISTIC):
        td = env.reset()
        frames = [render_frame(sc.world, 0, f"{label}, шаг 0", size, sc)] if render else []
        for t in range(task.max_steps(env)):
            td = env.step(exp.policy(td))
            steps.append(td.select("next"))
            msgs = message_symbols(sc.world)
            messages.append(msgs)
            if render:
                frames.append(render_frame(sc.world, 0, f"{label}, шаг {t + 1}", size, sc, msgs))
            td = step_mdp(td)
    env.close()
    metrics = episode_metrics(task.task, torch.stack(steps, dim=1), **load_thresholds(task.task))
    return frames, {k: float(v[0]) for k, v in metrics.items()}, messages


def load_demo(ckpt: Path, spec: Any, eval_comm: str = "intact") -> tuple[Any, Any]:
    """Загружает эксперимент из чекпоинта и задачу, на которой играет демо.

    Тот же путь, что у итоговой оценки (``marl.evaluate``): веса на CPU, задача из
    сохранённого эксперимента, режим абляции ``eval_comm``.

    Args:
        ckpt: файл чекпоинта ``.pt``.
        spec: ``RunSpec`` конфигурации (нужен для моделей встроенной задачи BenchMARL).
        eval_comm: режим абляции связи.

    Returns:
        Эксперимент с загруженными весами и задача.
    """
    from marl.config import build_task
    from marl.evaluate import load_experiment, task_with_mode
    from marl.tasks import MarlVmasTask

    exp = load_experiment(ckpt.parent.parent.parent, ckpt)
    # Модель встроенной задачи BenchMARL (пробы этапа 3e) играет на нашей задаче с тем же
    # сценарием VMAS: раскладка наблюдений та же, ключ state политика не читает.
    base = exp.task if isinstance(exp.task, MarlVmasTask) else build_task(spec)
    return exp, task_with_mode(base, eval_comm)


def show_window(frames: list[np.ndarray], title: str) -> None:
    """Показывает кадры в окне matplotlib (анимация ~10 кадров/с)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    fig, ax = plt.subplots(figsize=(5, 5))
    fig.canvas.manager.set_window_title(title)
    ax.axis("off")
    image = ax.imshow(frames[0])
    fig.tight_layout()

    def update(i: int) -> list:
        image.set_data(frames[i])
        return [image]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 // GIF_FPS,
                         blit=True, repeat=False)  # fmt: skip
    plt.show()
    del anim


def build_parser() -> argparse.ArgumentParser:
    """Аргументы CLI демо."""
    p = argparse.ArgumentParser(description="Демо обученных агентов (окно и/или GIF)")
    p.add_argument("--task", required=True,
                   choices=["spread", "tag", "speaker_listener", "reference"])  # fmt: skip
    p.add_argument("--algo", required=True, help="ippo | mappo")
    p.add_argument("--n", type=int, default=None, help="число агентов/хищников")
    p.add_argument("--comm", default=None, help="none | learned | builtin (по умолчанию из YAML)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=20_000, help="сид первого эпизода")
    p.add_argument("--checkpoint", type=Path, default=None, help="файл .pt или папка запуска")
    p.add_argument("--eval-comm", default="intact", help="абляция связи: intact|random|zero")
    p.add_argument("--gif", type=Path, default=None, help="сохранить GIF")
    p.add_argument("--no-window", action="store_true",
                   help="не показывать окно (без --gif — только метрики эпизодов)")  # fmt: skip
    p.add_argument("--show-messages", action="store_true", help="печатать символы по шагам")
    p.add_argument("--size", type=int, default=400, help="размер кадра, пикс.")
    return p


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI; возвращает код завершения."""
    args = build_parser().parse_args(argv)
    from marl.config import build_run_spec

    spec = build_run_spec(args.task, args.algo, 0, args.n, args.comm)
    args.config_id = make_config_id(spec.task, spec.algo, spec.n, spec.comm)
    ckpt = resolve_model(args)
    if ckpt is None:
        n_arg = "" if spec.n == 2 else f" --n {spec.n}"
        print(
            f"Нет модели {DEMO_MODELS_DIR / args.config_id}. Получить её:\n"
            f"  python -m marl.train --task {spec.task} --algo {spec.algo}{n_arg}"
            f" --comm {spec.comm} --seed 0\n"
            f"  python experiments/export_demo_models.py\n"
            f"или указать чекпоинт: --checkpoint results/runs/<run_id>",
            file=sys.stderr,
        )
        return 1
    torch.set_num_threads(1)
    exp, task = load_demo(ckpt, spec, args.eval_comm)
    print(f"Модель: {ckpt} ({int(exp.total_frames)} кадров обучения)")
    render = not args.no_window or args.gif is not None  # --no-window без --gif — только метрики
    all_frames: list[np.ndarray] = []
    all_metrics: list[dict[str, float]] = []
    for e in range(args.episodes):
        label = f"{args.config_id} · эп. {e + 1}"
        frames, metrics, messages = play_episode(
            exp, task, args.seed + e, args.size, label, render=render
        )
        all_frames += frames
        all_metrics.append(metrics)
        print(f"Эпизод {e + 1}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        if args.show_messages:
            if not messages or not messages[0]:
                print("  (у задачи нет канала связи)")
            for t, msgs in enumerate(messages):
                if msgs:
                    text = " ".join(f"a{i}:{'-' if s is None else s}" for i, s in msgs.items())
                    print(f"  шаг {t + 1:3d}: {text}")
    if args.episodes > 1:
        mean = {k: float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}
        print(f"Среднее по {args.episodes} эпизодам: "
              + ", ".join(f"{k}={v:.3f}" for k, v in mean.items()))  # fmt: skip
    if args.gif is not None:
        import imageio.v2 as imageio

        args.gif.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(args.gif, all_frames, duration=1000 / GIF_FPS, loop=0)
        print(f"GIF: {args.gif} ({len(all_frames)} кадров)")
    if not args.no_window:
        show_window(all_frames, args.config_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
