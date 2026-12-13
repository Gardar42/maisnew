"""Планки проверки масштаба: spread N=4, 5 (случайная и эвристика), tag N=3 (случайная).

    python results/stage3g/baselines.py

spread — функции ``experiments/sanity.py`` (те же, что в ``results/sanity/baselines.csv``);
tag — роллаут случайных действий и ``marl.metrics.tag_metrics`` (как в колбэке оценки).
100 эпизодов (батч сред), сид 10000. Выход: ``baselines.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[1] / "experiments"))

from sanity import EVAL_SEED, SpreadHeuristic, spread_eval  # noqa: E402

from marl.evaluate import rollout  # noqa: E402
from marl.metrics import tag_metrics  # noqa: E402
from marl.tasks import make_task  # noqa: E402

if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = []
    for n in (4, 5):
        task = make_task("spread", n=n)
        heur = SpreadHeuristic()
        rows.append({"task": f"spread_n{n}", "policy": "random", **spread_eval(task, None)})
        rows.append({"task": f"spread_n{n}", "policy": "heuristic",
                     **spread_eval(task, heur, heur.on_reset)})  # fmt: skip
    td = rollout(make_task("tag", n=3), None, 100, EVAL_SEED)
    rows.append({"task": "tag_n3", "policy": "random",
                 **{k: float(v.float().mean()) for k, v in tag_metrics(td).items()}})  # fmt: skip
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baselines.csv", index=False)
    print(df.round(3).to_string(index=False))
