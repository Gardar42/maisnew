"""Тест 6: метрики из наблюдений совпадают с метриками по позициям из ``world`` (батч сред)."""

import pytest
import torch
from torchrl.envs.utils import step_mdp

from marl.evaluate import scenario_of
from marl.metrics import EvalMetricsCallback, episode_metrics
from marl.tasks import make_task

E, T = 16, 12


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _rollout(task):
    """Случайная политика, T шагов; возвращает роллаут [E, T] и сценарий после каждого шага."""
    env = task.get_env_fun(num_envs=E, continuous_actions=False, seed=7, device="cpu")()
    sc = scenario_of(env)
    td, tds, worlds = env.reset(), [], []
    for _ in range(T):
        td = env.step(env.rand_action(td))
        tds.append(td.select("next").clone())
        worlds.append(_snapshot(task.task, sc))
        td = step_mdp(td)
    return torch.stack(tds, dim=1), worlds


def _snapshot(task, sc):
    agents = torch.stack([a.state.pos for a in sc.world.agents], 1).clone()
    lms = torch.stack([lm.state.pos for lm in sc.world.landmarks], 1).clone()
    snap = {"agents": agents, "landmarks": lms}
    if task == "spread":
        ag = sc.world.agents
        snap["contacts"] = sum(
            sc.world.is_overlapping(ag[i], ag[j]).float()
            for i in range(len(ag)) for j in range(i + 1, len(ag))
        )  # fmt: skip
    if task == "speaker_listener":
        snap["goal"] = sc.goal_pos().clone()
    if task == "reference":
        snap["goals"] = (sc.goal_pos(0).clone(), sc.goal_pos(1).clone())
    if task == "tag":
        prey = sc.world.agents[-1]
        snap["catches"] = sum(sc.is_collision(a, prey).float() for a in sc.world.agents[:-1])
    return snap


@pytest.mark.parametrize("comm", ["none", "learned"])
def test_spread_metrics_match_world(comm):
    td, w = _rollout(make_task("spread", n=4, comm=comm))
    m = episode_metrics("spread", td, cover_threshold=0.15)
    min_d = [torch.cdist(s["landmarks"], s["agents"]).min(-1).values for s in w]
    assert torch.allclose(m["mean_min_dist"], torch.stack(min_d).sum(-1).mean(0), atol=1e-5)
    assert torch.allclose(m["coverage"], (min_d[-1] < 0.15).float().mean(-1))
    assert torch.allclose(m["collisions"], sum(s["contacts"] for s in w))
    expected_ret = td["next", "agents", "reward"].squeeze(-1).sum(1).mean(-1)
    assert torch.allclose(m["team_return"], expected_ret)


def test_tag_metrics_match_world():
    td, w = _rollout(make_task("tag", n=3))
    m = episode_metrics("tag", td)
    assert torch.allclose(m["catches"], sum(s["catches"] for s in w))
    dist = torch.stack([_norm(s["agents"][:, :-1] - s["agents"][:, -1:]) for s in w])
    assert torch.allclose(m["mean_dist_to_prey"], dist.mean((0, 2)), atol=1e-5)


def test_speaker_listener_metrics_match_world():
    td, w = _rollout(make_task("speaker_listener"))
    m = episode_metrics("speaker_listener", td, success_threshold=0.075)
    final = _norm(w[-1]["agents"][:, 1] - w[-1]["goal"])
    assert torch.allclose(m["final_dist"], final, atol=1e-5)
    assert torch.equal(m["success"], (final < 0.075).float())


def test_reference_metrics_match_world():
    td, w = _rollout(make_task("reference"))
    m = episode_metrics("reference", td)
    g0, g1 = w[-1]["goals"]
    a = w[-1]["agents"]
    expected = (_norm(a[:, 1] - g0) + _norm(a[:, 0] - g1)) / 2
    assert torch.allclose(m["final_dist"], expected, atol=1e-5)


def test_callback_writes_csv(tmp_path):
    td, _ = _rollout(make_task("spread", n=3))

    class _Exp:
        total_frames = 6000

    cb = EvalMetricsCallback("spread", tmp_path / "eval_metrics.csv")
    cb.experiment = _Exp()
    cb.on_evaluation_end(list(td.unbind(0)))
    lines = (tmp_path / "eval_metrics.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == E + 1
    assert lines[0].startswith("frames,eval_comm,phase,episode,team_return")
