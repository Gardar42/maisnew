"""Этап 3h: связь vs без связи (spread N=3, N=4), абляция, кривые. Исходные запуски не меняются.

Итоговая оценка — финальные чекпоинты, 100 эпизодов, батч VMAS с сидом 10000 (одни и те же начальные
расстановки для всех моделей), детерминированные действия (``marl.evaluate.rollout``).
«Все точки покрыты» — доля эпизодов с ``coverage == 1`` на последнем шаге.

Без связи: N=3 — stage3f (сиды обучения 1, 2; запусков с сидом 0 в текущем формате нет: чекпоинты
stage3e не загружаются нынешним классом задачи — другой набор transform'ов), N=4 — stage3g (сид 0).

    CUDA_VISIBLE_DEVICES= python results/stage3h/analyze.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from marl.config import load_thresholds  # noqa: E402
from marl.evaluate import load_experiment, rollout, task_with_mode  # noqa: E402
from marl.metrics import episode_metrics  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results"
D = R / "stage3h"
SEED = 10_000
ALGOS = ["ippo", "mappo"]
COLOR = {"ippo": "#257de0", "mappo": "#f47230"}


def models() -> list[dict]:
    """Список моделей для оценки: (N, алгоритм, связь, сид обучения, папка запуска)."""
    out = []
    for a in ALGOS:
        for s in (1, 2):
            out.append({"n": 3, "algo": a, "comm": "none", "seed": s,
                        "dir": R / "stage3f" / "runs" / f"spread_{a}_n3_none_s{s}"})
        out.append({"n": 4, "algo": a, "comm": "none", "seed": 0,
                    "dir": R / "stage3g" / "runs" / f"spread_{a}_n4_none_s0"})
        for n in (3, 4):
            out.append({"n": n, "algo": a, "comm": "learned", "seed": 0,
                        "dir": D / "runs" / f"spread_{a}_n{n}_learned_s0"})
    return out


def final_eval() -> pd.DataFrame:
    """Итоговая оценка всех моделей (связь — в режимах intact / random / zero)."""
    th = load_thresholds("spread")
    rows = []
    for m in models():
        exp = load_experiment(m["dir"])
        modes = ["intact", "random", "zero"] if m["comm"] == "learned" else ["intact"]
        for mode in modes:
            task = task_with_mode(exp.task, mode)
            met = episode_metrics("spread", rollout(task, exp.policy, 100, SEED), **th)
            rows.append({**{k: m[k] for k in ("n", "algo", "comm", "seed")}, "mode": mode,
                         "frames": int(exp.total_frames),
                         "mean_min_dist": float(met["mean_min_dist"].mean()),
                         "coverage": float(met["coverage"].mean()),
                         "all_covered": float((met["coverage"] >= 1.0 - 1e-6).float().mean()),
                         "collisions": float(met["collisions"].mean()),
                         "team_return": float(met["team_return"].mean())})
            print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def curves() -> pd.DataFrame:
    """Кривые оценки при обучении (100 эпизодов на точку), в т. ч. доля «все точки покрыты»."""
    runs = [(3, a, "none", R / "stage3f" / "runs" / f"spread_{a}_n3_none_s{s}") for a in ALGOS
            for s in (1, 2)]
    runs += [(4, a, "none", R / "stage3g" / "runs" / f"spread_{a}_n4_none_s0") for a in ALGOS]
    runs += [(n, a, "learned", D / "runs" / f"spread_{a}_n{n}_learned_s0") for a in ALGOS
             for n in (3, 4)]
    out = []
    for n, a, comm, d in runs:
        e = pd.read_csv(d / "eval_metrics.csv")
        e = e[(e.phase == "train") & (e.eval_comm == "intact")]
        e = e.assign(all_covered=(e.coverage >= 1.0 - 1e-6).astype(float))
        g = e.groupby("frames")[["mean_min_dist", "coverage", "all_covered", "collisions"]].mean()
        out.append(g.reset_index().assign(n=n, algo=a, comm=comm, run=d.name))
    c = pd.concat(out, ignore_index=True)
    return c.groupby(["n", "algo", "comm", "frames"]).mean(numeric_only=True).reset_index()


def plot_curves(c: pd.DataFrame) -> None:
    """Кривые: строки N = 3, 4; столбцы — метрики; цвет — алгоритм, штрих — со связью."""
    metrics = [("mean_min_dist", "сумма расстояний ориентир → агент\n(меньше — лучше)"),
               ("coverage", "доля покрытых ориентиров"),
               ("all_covered", "доля эпизодов «все покрыты»"),
               ("collisions", "столкновений за эпизод")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, n in enumerate((3, 4)):
        for j, (m, label) in enumerate(metrics):
            ax = axes[i, j]
            for (a, comm), g in c[c.n == n].groupby(["algo", "comm"]):
                y = g[m].rolling(5, min_periods=1).mean()  # сглаживание по 5 точкам (300 тыс.)
                ax.plot(g.frames / 1e6, y, "--" if comm == "learned" else "-", color=COLOR[a],
                        label=f"{a.upper()}, {'со связью' if comm == 'learned' else 'без связи'}")
            ax.set_title(f"spread N={n}: {label.splitlines()[0]}", fontsize=10)
            ax.set_xlabel("кадры, млн")
            ax.set_ylabel(label, fontsize=9)
            ax.grid(alpha=0.25)
            if m in ("coverage", "all_covered"):
                ax.set_ylim(-0.03, 1.03)
    axes[0, 0].legend(fontsize=8)
    fig.text(0.99, 0.005, "без связи N=3 — среднее сидов 1–2 (stage3f), N=4 — сид 0 (stage3g); "
             "со связью — сид 0; скользящее среднее по 5 точкам", ha="right", fontsize=7,
             color="gray")
    fig.tight_layout()
    fig.savefig(D / "curves.png", dpi=150)


def main() -> None:
    """Оценка, кривые, таблицы."""
    torch.set_num_threads(4)
    c = curves()
    c.to_csv(D / "curves.csv", index=False)
    plot_curves(c)
    marks = [1.98e6, 4.02e6, 6e6, 7.98e6, 10.02e6, 12e6]
    pts = c[c.frames.isin(marks)]
    print(pts.round(3).to_string(index=False))
    f = final_eval()
    f.to_csv(D / "final_eval.csv", index=False)


if __name__ == "__main__":
    main()
