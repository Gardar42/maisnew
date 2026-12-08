"""Проверка, что обучение действительно работает (этап 3, VMAS).

1. Планки на spread N=3: случайная политика (нижняя) и эвристика (верхняя: каждый агент
   идёт к «своему» ориентиру по оптимальному назначению). Эвристика должна давать высокое
   покрытие — иначе ошибка в метрике или пороге.
2. Обучение spread N=3 и speaker_listener алгоритмами IPPO и MAPPO (сид 0) параллельно.
3. Анализ: кривые оценки, плато, метрики обученных политик против планок, GIF; для
   speaker_listener — сравнение с уровнем «слушающий стоит в центроиде ориентиров».

Запуск::

    python experiments/sanity.py --baselines-only
    python experiments/sanity.py [--frames 5000000] [--workers 4] [--skip-train]

Результаты: ``results/sanity/`` (runs/, summary.csv, curves.png, *.gif).
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from marl.utils import RESULTS_DIR, scalars_dir  # noqa: E402

RUNS = [("spread", "ippo"), ("spread", "mappo"), ("speaker_listener", "ippo"),
        ("speaker_listener", "mappo")]  # fmt: skip
EVAL_EPISODES = 100
EVAL_SEED = 10_000
COVER_THRESHOLD = 0.15  # радиус агента в VMAS simple_spread (см. docs/dev_notes.md)
SUCCESS_THRESHOLD = 0.075  # радиус слушающего в VMAS simple_speaker_listener
GIF_ENVS = 3
# Компонента дискретного движения VMAS: 0 — стоять, 1 — минус, 2 — плюс; индекс = x * 3 + y.
_COMPONENT = {-1: 1, 0: 0, 1: 2}


def train_worker(task: str, algo: str, frames: int, runs_dir: str) -> str:
    """Обучает один запуск в отдельном процессе (уровень модуля — для spawn)."""
    from marl.config import build_run_spec
    from marl.train import train

    torch.set_num_threads(1)
    spec = build_run_spec(task, algo, seed=0, n=3 if task == "spread" else None, frames=frames)
    return str(train(spec, Path(runs_dir), force=True))


# ---------------------------------------------------------------- метрики по позициям world


def _positions(entities: list[Any]) -> torch.Tensor:
    return torch.stack([e.state.pos for e in entities], dim=1)  # [B, n, 2]


class SpreadRecorder:
    """Считает метрики spread по позициям из ``world`` на каждом шаге и собирает кадры GIF."""

    def __init__(self, gif: bool = False) -> None:
        """Создаёт пустой накопитель."""
        self.sum_min_dist: list[torch.Tensor] = []
        self.collisions: list[torch.Tensor] = []
        self.final_min: torch.Tensor | None = None
        self.frames: list[list[np.ndarray]] = [[] for _ in range(GIF_ENVS)] if gif else []

    def on_step(self, t: int, env: Any, td: Any) -> None:
        """Обработчик шага для ``run_episodes``."""
        from marl.demo import render_frame
        from marl.evaluate import scenario_of

        world = scenario_of(env).world
        agents, lms = _positions(world.agents), _positions(world.landmarks)
        dist = torch.cdist(lms, agents)  # [B, L, N]
        min_d = dist.min(dim=-1).values  # [B, L]
        self.sum_min_dist.append(min_d.sum(-1))
        self.final_min = min_d
        radii = torch.tensor([float(a.shape.radius) for a in world.agents])
        pair = torch.cdist(agents, agents) < (radii[:, None] + radii[None, :])
        n = len(world.agents)
        upper = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        self.collisions.append((pair & upper).sum(dim=(-1, -2)).float())
        for i, frames in enumerate(self.frames):
            frames.append(render_frame(world, i, title=f"шаг {t + 1}"))

    def metrics(self) -> dict[str, float]:
        """Средние по эпизодам метрики."""
        return {
            "mean_min_dist": float(torch.stack(self.sum_min_dist).mean()),
            "coverage": float((self.final_min < COVER_THRESHOLD).float().mean()),
            "collisions": float(torch.stack(self.collisions).sum(0).mean()),
        }


class SpreadHeuristic:
    """Эвристика spread: назначение агент→ориентир в начале эпизода и движение к нему.

    Направление по каждой оси — знак ``delta - k * vel`` (торможение), с мёртвой зоной.
    """

    def __init__(self, k_brake: float = 0.6, dead_zone: float = 0.03) -> None:
        """Задаёт коэффициент торможения и мёртвую зону."""
        self.k_brake, self.dead_zone = k_brake, dead_zone
        self.env: Any = None
        self.target: torch.Tensor | None = None

    def on_reset(self, env: Any) -> None:
        """Запоминает среду и назначает ориентиры (венгерский алгоритм, scipy)."""
        from scipy.optimize import linear_sum_assignment

        from marl.evaluate import scenario_of

        self.env = env
        world = scenario_of(env).world
        agents, lms = _positions(world.agents), _positions(world.landmarks)
        cost = torch.cdist(agents, lms)
        target = torch.empty(agents.shape[:2], dtype=torch.long)
        for b in range(cost.shape[0]):
            rows, cols = linear_sum_assignment(cost[b].numpy())
            target[b, rows] = torch.as_tensor(cols)
        self.target = target

    def __call__(self, td: Any) -> Any:
        """Выбирает действия всех агентов для текущего шага."""
        from marl.evaluate import scenario_of

        world = scenario_of(self.env).world
        agents, lms = _positions(world.agents), _positions(world.landmarks)
        vel = torch.stack([a.state.vel for a in world.agents], dim=1)
        goal = torch.gather(lms, 1, self.target[..., None].expand(-1, -1, 2))
        desired = goal - agents - self.k_brake * vel
        direction = torch.where(desired.abs() > self.dead_zone, desired.sign(), 0).long()
        comp = direction.clone()
        for d, c in _COMPONENT.items():
            comp[direction == d] = c
        td.set(("agents", "action"), comp[..., 0] * 3 + comp[..., 1])
        return td


def spread_eval(task: Any, policy: Any, on_reset: Any = None, gif: Path | None = None) -> dict:
    """Метрики spread для политики (или эвристики/случайной) на 100 эпизодах."""
    from marl.evaluate import run_episodes

    rec = SpreadRecorder(gif=gif is not None)
    ret = run_episodes(task, policy, EVAL_EPISODES, EVAL_SEED, rec.on_step, on_reset)
    if gif is not None:
        imageio.mimsave(gif, [f for frames in rec.frames for f in frames], duration=0.1, loop=0)
    return {"team_return": float(ret["agents"].mean()), **rec.metrics()}


# ------------------------------------------------------------------- speaker_listener


def _move_action(desired: torch.Tensor, dead_zone: float = 0.03) -> torch.Tensor:
    """Индекс дискретного движения VMAS (x * 3 + y) по знаку желаемого смещения ``[..., 2]``."""
    direction = torch.where(desired.abs() > dead_zone, desired.sign(), 0).long()
    comp = direction.clone()
    for d, c in _COMPONENT.items():
        comp[direction == d] = c
    return comp[..., 0] * 3 + comp[..., 1]


class SpeakerListenerOracle:
    """Оракул speaker_listener, использующий только наблюдения агентов.

    Говорящий: по цвету цели в своём наблюдении находит номер ориентира и говорит его
    символом (действие = символ, движение 0). Слушающий: берёт последний полученный символ
    (one-hot в конце наблюдения) и идёт к ориентиру с этим номером; пока символа нет — стоит.
    """

    def __init__(self, colors: torch.Tensor, k_brake: float = 0.6) -> None:
        """Принимает таблицу цветов ориентиров ``[3, 3]``."""
        self.colors, self.k_brake = colors, k_brake

    def __call__(self, td: Any) -> Any:
        """Выбирает действия говорящего и слушающего."""
        color = td["speaker", "observation"][:, 0]  # [B, 3]
        symbol = torch.cdist(color, self.colors).argmin(-1)  # номер цели по цвету
        td.set(("speaker", "action"), symbol[:, None])  # движение 0 -> индекс = символ
        obs = td["listener", "observation"][:, 0]  # [vel(2), lm_rel(6), comm(3)]
        vel, lm_rel, comm = obs[:, :2], obs[:, 2:8].reshape(-1, 3, 2), obs[:, 8:11]
        heard = comm.argmax(-1)
        target = lm_rel[torch.arange(len(heard)), heard]
        action = _move_action(target - self.k_brake * vel)
        action[comm.sum(-1) == 0] = 0  # первый шаг: сообщения ещё нет
        td.set(("listener", "action"), action[:, None])
        return td


def listener_eval(task: Any, policy: Any, gif: Path | None = None) -> dict:
    """``team_return`` и ``final_dist`` слушающего; плюс уровень «слушающий в центроиде»."""
    from marl.demo import render_frame
    from marl.evaluate import run_episodes, scenario_of

    out: dict[str, Any] = {}
    frames: list[list[np.ndarray]] = [[] for _ in range(GIF_ENVS)] if gif else []

    def on_reset(env: Any) -> None:
        sc = scenario_of(env)
        center = _positions(sc.world.landmarks).mean(dim=1)
        out["center_dist"] = torch.linalg.vector_norm(center - sc.goal_pos(), dim=-1)

    def on_step(t: int, env: Any, td: Any) -> None:
        sc = scenario_of(env)
        listener = sc.world.agents[1]
        out["final_dist"] = torch.linalg.vector_norm(listener.state.pos - sc.goal_pos(), dim=-1)
        for i, fr in enumerate(frames):
            fr.append(render_frame(sc.world, i, title=f"шаг {t + 1}, цель {int(sc.goal_idx[i])}"))

    ret = run_episodes(task, policy, EVAL_EPISODES, EVAL_SEED, on_step, on_reset)
    if gif is not None:
        imageio.mimsave(gif, [f for fr in frames for f in fr], duration=0.1, loop=0)
    return {
        "team_return": float(ret["listener"].mean()),
        "final_dist": float(out["final_dist"].mean()),
        "success": float((out["final_dist"] < SUCCESS_THRESHOLD).float().mean()),
        "center_final_dist": float(out["center_dist"].mean()),
        # награда шага VMAS = -2 * dist; слушающий стоит в центроиде весь эпизод
        "center_team_return": float((-2 * out["center_dist"] * task.max_steps(None)).mean()),
    }


# ------------------------------------------------------------------- кривые и сводка


def read_curve(run_dir: Path) -> pd.DataFrame:
    """Кривая оценки: кадры и средняя награда эпизода в исходных единицах.

    Берётся ``team_return`` из ``eval_metrics.csv`` (``phase=train``): с нормировкой награды
    лог BenchMARL ``eval_reward_episode_reward_mean`` в нормированных единицах. Для старых
    прогонов без ``eval_metrics.csv`` — лог BenchMARL (тогда нормировки ещё не было).
    """
    from marl.metrics import EVAL_METRICS_FILE

    metrics = Path(run_dir) / EVAL_METRICS_FILE
    if metrics.exists():
        df = pd.read_csv(metrics)
        df = df[(df.phase == "train") & (df.eval_comm == "intact")]
        col = "team_return" if "team_return" in df else "predator_return"
        curve = df.groupby("frames", as_index=False)[col].mean()
        return curve.rename(columns={col: "r"})[["frames", "r"]]
    sc = scalars_dir(run_dir)
    ev = pd.read_csv(sc / "eval_reward_episode_reward_mean.csv", header=None, names=["it", "r"])
    fr = pd.read_csv(sc / "counters_total_frames.csv", header=None, names=["it", "frames"])
    return ev.merge(fr, on="it")[["frames", "r"]]


def plateau_stats(curve: pd.DataFrame, k: int = 10) -> dict[str, float]:
    """Прирост за последние ``k`` точек оценки относительно полного прироста."""
    r = curve["r"].to_numpy()
    total = r[-k:].mean() - r[0]
    late = r[-k:].mean() - r[-2 * k : -k].mean()
    return {"gain_total": total, "gain_last": late, "late_share": late / abs(total)}


def baselines(out: Path) -> list[dict]:
    """Планки: случайная политика и эвристика на spread N=3, 5, 7; уровни speaker_listener."""
    from marl.tasks import make_task

    rows = []
    for n in (3, 5, 7):
        task = make_task("spread", n=n)
        heur = SpreadHeuristic()
        gif = out / "spread_heuristic.gif" if n == 3 else None
        rows.append({"task": f"spread_n{n}", "policy": "random", **spread_eval(task, None)})
        rows.append({"task": f"spread_n{n}", "policy": "heuristic",
                     **spread_eval(task, heur, heur.on_reset, gif=gif)})  # fmt: skip
    sl = make_task("speaker_listener")
    m = listener_eval(sl, None)
    rows.append({"task": "speaker_listener", "policy": "random", **m})
    from marl.scenarios.goals import SPEAKER_LISTENER_COLORS

    oracle = SpeakerListenerOracle(torch.tensor(SPEAKER_LISTENER_COLORS))
    m_or = listener_eval(sl, oracle, gif=out / "speaker_listener_oracle.gif")
    rows.append({"task": "speaker_listener", "policy": "oracle",
                 **{k: v for k, v in m_or.items() if not k.startswith("center")}})  # fmt: skip
    rows.append(
        {
            "task": "speaker_listener",
            "policy": "listener_at_center",
            "team_return": m["center_team_return"],
            "final_dist": m["center_final_dist"],
        }
    )
    return rows


def main() -> None:
    """Точка входа CLI."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames", type=int, default=5_000_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "sanity")
    p.add_argument("--baselines-only", action="store_true", help="только планки, без обучения")
    p.add_argument("--skip-train", action="store_true", help="только анализ готовых запусков")
    args = p.parse_args()
    torch.set_num_threads(1)
    runs_dir = args.out / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    rows = baselines(args.out)

    if not args.baselines_only:
        if not args.skip_train:
            with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
                futs = [
                    pool.submit(train_worker, t, a, args.frames, str(runs_dir)) for t, a in RUNS
                ]
                for f in futs:
                    print("обучено:", f.result(), flush=True)

        from marl.evaluate import load_experiment

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for task_name, ax in zip(("spread", "speaker_listener"), axes, strict=True):
            for algo in ("ippo", "mappo"):
                suffix = "n3_none" if task_name == "spread" else "n2_builtin"
                run_dir = runs_dir / f"{task_name}_{algo}_{suffix}_s0"
                info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
                exp = load_experiment(run_dir)
                gif = args.out / f"{task_name}_{algo}.gif"
                if task_name == "spread":
                    m = spread_eval(exp.task, exp.policy, gif=gif)
                else:
                    m = listener_eval(exp.task, exp.policy, gif=gif)
                    m = {k: v for k, v in m.items() if not k.startswith("center")}
                curve = read_curve(run_dir)
                ax.plot(curve["frames"], curve["r"], label=algo.upper())
                label = "spread_n3" if task_name == "spread" else task_name
                rows.append({"task": label, "policy": algo, **m, **plateau_stats(curve),
                             "frames": info["frames_effective"],
                             "wall_time_s": info["wall_time_s"]})  # fmt: skip
            ax.set_title(f"{task_name}: награда оценки (детерминированная политика)")
            ax.set_xlabel("кадры")
            ax.set_ylabel("средняя награда за эпизод")
            ax.legend()
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out / "curves.png", dpi=150)

    df = pd.DataFrame(rows)
    df.to_csv(args.out / ("baselines.csv" if args.baselines_only else "summary.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
