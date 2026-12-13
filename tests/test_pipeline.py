"""Тесты 8–11: конфиги и CLI, сетка (dry-run, шарды), короткое обучение, агрегация."""

import json
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from marl.config import (
    build_algorithm_config,
    build_experiment_config,
    build_run_spec,
    load_thresholds,
    load_yaml,
    parse_overrides,
    split_overrides,
)
from marl.utils import CONFIG_DIR, PROJECT_ROOT

sys.path.insert(0, str(PROJECT_ROOT / "experiments"))
import aggregate  # noqa: E402
import run_grid  # noqa: E402

# --------------------------------------------------------------------- тест 8: конфиги


def test_yaml_load_and_cli_overrides(tmp_path):
    for name in ("experiment", "ippo", "mappo", "model", "grid"):
        assert load_yaml(CONFIG_DIR / f"{name}.yaml")
    ov = parse_overrides(["lr=0.001", "algo.entropy_coef=0.05", "evaluation=false"])
    assert ov == {"lr": 0.001, "algo.entropy_coef": 0.05, "evaluation": False}
    exp_ov, algo_ov = split_overrides(ov)
    spec = build_run_spec("spread", "mappo", seed=3, n=5, frames=120_000)
    cfg = build_experiment_config(spec, tmp_path, exp_ov)
    assert cfg.lr == 0.001 and cfg.evaluation is False
    assert build_algorithm_config("mappo", algo_ov).entropy_coef == 0.05
    assert (
        build_algorithm_config("ippo").entropy_coef == build_algorithm_config("mappo").entropy_coef
    )
    assert load_thresholds("spread") == {"cover_threshold": 0.15}


@pytest.mark.parametrize(("args", "run_id"), [
    (("spread", "mappo", 3, 5, "learned"), "spread_mappo_n5_learned_s3"),
    (("tag", "ippo", 0, 7, None), "tag_ippo_n7_none_s0"),
    (("speaker_listener", "mappo", 9, None, None), "speaker_listener_mappo_n2_builtin_s9"),
])  # fmt: skip
def test_run_id(args, run_id):
    task, algo, seed, n, comm = args
    assert build_run_spec(task, algo, seed, n, comm).run_id == run_id


def test_invalid_comm_rejected():
    with pytest.raises(ValueError):
        build_run_spec("tag", "ippo", 0, 3, "learned")


# --------------------------------------------------------------------- тест 9: сетка


def test_grid_full_160_and_shards():
    grid = load_yaml(CONFIG_DIR / "grid.yaml")
    jobs = run_grid.build_jobs(grid, "full")
    assert len(jobs) == 160  # spread 60 + spread learned 20 + tag 60 + speaker_listener 20
    assert len({j.run_id for j in jobs}) == 160
    assert {j.task for j in jobs} == {"spread", "tag", "speaker_listener"}
    shards = [run_grid.shard(jobs, f"{i}/3") for i in range(3)]
    ids = [{j.run_id for j in s} for s in shards]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert ids[0] | ids[1] | ids[2] == {j.run_id for j in jobs}
    learned = next(j for j in jobs if j.comm == "learned")
    assert learned.eval_modes == ("intact", "random", "zero")


def test_grid_smoke_profile_and_dry_run(capsys):
    jobs = run_grid.build_jobs(load_yaml(CONFIG_DIR / "grid.yaml"), "smoke")
    assert {j.n for j in jobs if j.task != "speaker_listener"} == {3}
    assert {j.seed for j in jobs} == {0, 1}
    run_grid.main(["--profile", "full", "--dry-run", "--shard", "1/3"])
    assert "запусков 53" in capsys.readouterr().out  # 160 запусков, шард 1/3 — 1, 4, ..., 157


# --------------------------------------------------------------------- тест 10: обучение

TINY = ["on_policy_n_envs_per_worker=2", "on_policy_collected_frames_per_batch=200",
        "on_policy_minibatch_size=100", "on_policy_n_minibatch_iters=1",
        "evaluation_interval=200", "evaluation_episodes=2", "train_device=cpu"]  # fmt: skip


def test_short_training_writes_csv(tmp_path):
    from marl.train import train

    spec = build_run_spec("spread", "mappo", seed=0, n=3, frames=400)
    run_dir = train(spec, tmp_path, parse_overrides(TINY))
    info = json.loads((run_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["run_id"] == "spread_mappo_n3_none_s0"
    df = pd.read_csv(run_dir / "eval_metrics.csv")
    assert set(df["frames"]) == {200, 400} and len(df) == 4
    assert {"team_return", "coverage", "mean_min_dist", "collisions"} <= set(df.columns)


# --------------------------------------------------------------------- тест 11: агрегация


def _fake_run(root, algo, seed, finals, curve):
    d = root / f"spread_{algo}_n3_none_s{seed}"
    d.mkdir()
    info = {"task": "spread", "algo": algo, "n": 3, "comm": "none", "seed": seed,
            "wall_time_s": 10.0 + seed}  # fmt: skip
    (d / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    rows = [{"frames": f, "eval_comm": "intact", "phase": "train", "episode": 0,
             "team_return": r, "coverage": 0, "mean_min_dist": 1, "collisions": 0}
            for f, r in curve]  # fmt: skip
    rows += [{"frames": 1000, "eval_comm": "intact", "phase": "final", "episode": i,
              "team_return": v, "coverage": 0.5, "mean_min_dist": 1, "collisions": 0}
             for i, v in enumerate(finals)]  # fmt: skip
    pd.DataFrame(rows).to_csv(d / "eval_metrics.csv", index=False)


def test_aggregate_mean_std_ci(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    seed_values = {0: [1.0, 3.0], 1: [4.0, 6.0], 2: [7.0, 9.0]}  # средние по сиду: 2, 5, 8
    curve = [(100, 0.0), (200, 5.0), (300, 10.0), (400, 10.0)]
    for seed, finals in seed_values.items():
        _fake_run(runs, "ippo", seed, finals, curve)
        _fake_run(runs, "mappo", seed, [v + 10 for v in finals], curve)
    res = aggregate.aggregate(runs, tmp_path / "summary")
    s = res["summary"].set_index(["algo", "metric"])
    row = s.loc[("ippo", "team_return")]
    means = np.array([2.0, 5.0, 8.0])
    assert row["mean"] == pytest.approx(5.0)
    assert row["std"] == pytest.approx(np.std(means, ddof=1))
    assert row["ci95"] == pytest.approx(stats.t.ppf(0.975, 2) * 3.0 / np.sqrt(3))
    assert row["n_seeds"] == 3
    assert s.loc[("mappo", "team_return"), "mean"] == pytest.approx(15.0)
    assert s.loc[("ippo", "wall_time_s"), "mean"] == pytest.approx(11.0)
    t = res["tests"]
    p = t[(t.comparison == "ippo_vs_mappo") & (t.metric == "team_return")]["p_value"].item()
    assert p == pytest.approx(stats.mannwhitneyu([2, 5, 8], [12, 15, 18]).pvalue)
    # сглаженная (окно 5) кривая 0, 2.5, 5, 6.25: 90% прироста достигается на 400 кадрах
    assert s.loc[("ippo", "sample_efficiency"), "mean"] == pytest.approx(400)
    lc = res["learning_curves"]
    assert set(lc.columns) >= {"frames", "mean", "std", "n_seeds"}
    assert (tmp_path / "summary" / "summary.csv").exists()
