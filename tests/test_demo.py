"""Демо: отрисовка кадров, символы сообщений, медианный сид, подсказка при отсутствии модели."""

import importlib.util

import pytest
import torch

from marl.demo import main, message_symbols, render_frame
from marl.evaluate import scenario_of
from marl.tasks import make_task
from marl.utils import PROJECT_ROOT


def _scenario(task):
    env = task.get_env_fun(num_envs=2, continuous_actions=False, seed=0, device="cpu")()
    env.reset()
    return env, scenario_of(env)


@pytest.mark.parametrize("name", ["spread", "tag", "speaker_listener", "reference"])
def test_render_frame(name):
    env, sc = _scenario(make_task(name))
    frame = render_frame(sc.world, 1, "кадр", size=200, scenario=sc, messages={0: 1})
    assert frame.shape == (200, 200, 3) and frame.dtype.name == "uint8"
    assert frame.min() < 200  # что-то нарисовано


def test_message_symbols_follow_actions():
    env, sc = _scenario(make_task("spread", n=3, comm="learned"))
    assert message_symbols(sc.world, 0) == {0: None, 1: None, 2: None}  # после сброса нулей
    td = env.reset()
    action = torch.tensor([[1, 2, 3], [0, 0, 0]])  # среда 0: символы 1, 2, 3 (a % 4)
    td["agents", "action"] = action
    env.step(td)
    assert message_symbols(sc.world, 0) == {0: 1, 1: 2, 2: 3}
    assert message_symbols(_scenario(make_task("tag"))[1].world, 0) == {}  # все молчат


def test_median_seed():
    spec = importlib.util.spec_from_file_location(
        "export_demo_models", PROJECT_ROOT / "experiments" / "export_demo_models.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    scores = {0: 1.0, 1: 3.0, 2: 2.0, 3: 4.0}
    assert mod.median_seed(scores, lower_is_better=True) == 2  # порядок 0, 2, 1, 3
    assert mod.median_seed(scores, lower_is_better=False) == 1  # порядок 3, 1, 2, 0
    assert (
        mod.RUN_ID.match("speaker_listener_mappo_as_n2_builtin_s7")["task"] == "speaker_listener"
    )


def test_missing_model_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("marl.demo.DEMO_MODELS_DIR", tmp_path)
    assert main(["--task", "tag", "--algo", "ippo", "--n", "5", "--no-window"]) == 1
    err = capsys.readouterr().err
    assert "python -m marl.train --task tag --algo ippo --n 5 --comm none" in err


def test_demo_path_matches_evaluation(tmp_path):
    """Демо-путь и оценочный путь на одной модели и одних сидах дают одинаковые метрики."""
    from marl.config import build_run_spec, load_thresholds, parse_overrides
    from marl.demo import load_demo, play_episode
    from marl.evaluate import rollout
    from marl.metrics import episode_metrics
    from marl.train import train
    from marl.utils import find_checkpoint

    tiny = ["on_policy_n_envs_per_worker=2", "on_policy_collected_frames_per_batch=200",
            "on_policy_minibatch_size=100", "on_policy_n_minibatch_iters=1",
            "evaluation_interval=200", "evaluation_episodes=2", "train_device=cpu"]  # fmt: skip
    spec = build_run_spec("spread", "ippo", seed=0, n=3, frames=200)
    run_dir = train(spec, tmp_path, parse_overrides(tiny))
    exp, task = load_demo(find_checkpoint(run_dir), spec)
    thresholds = load_thresholds("spread")
    for seed in (20_000, 20_001):
        demo_metrics = play_episode(exp, task, seed, 100, "", render=False)[1]
        ev = episode_metrics("spread", rollout(task, exp.policy, 1, seed), **thresholds)
        for name, value in demo_metrics.items():
            assert value == pytest.approx(float(ev[name][0]), abs=1e-5), name
