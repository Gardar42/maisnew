"""Тесты 1–3 и проверки сценариев VMAS (размерности сверены с experiments/inspect_envs.py)."""

import pickle

import pytest
import torch
from torchrl.envs.utils import step_mdp

from marl.evaluate import scenario_of
from marl.tasks import MAX_STEPS, make_task

# (N, obs, state) из вывода inspect_envs.py, см. docs/dev_notes.md, раздел 9.
SPREAD_DIMS = [(3, 14, 42), (5, 22, 110), (7, 30, 210)]


def _env(task, num_envs=4, seed=0):
    return task.get_env_fun(num_envs=num_envs, continuous_actions=False, seed=seed, device="cpu")()


@pytest.mark.parametrize(("n", "obs_dim", "state_dim"), SPREAD_DIMS)
def test_spread_dims(n, obs_dim, state_dim):
    task = make_task("spread", n=n)
    env = _env(task)
    assert task.group_map(env) == {"agents": [f"agent_{i}" for i in range(n)]}
    assert tuple(task.observation_spec(env)["agents", "observation"].shape) == (n, obs_dim)
    assert tuple(task.state_spec(env)["state"].shape) == (state_dim,)
    assert task.action_spec(env)["agents", "action"].space.n == 9
    td = env.rollout(MAX_STEPS + 5)
    assert td.batch_size == (4, MAX_STEPS)  # эпизод — ровно MAX_STEPS шагов
    assert td["next", "agents", "reward"].shape == (4, MAX_STEPS, n, 1)
    assert td["state"].shape == (4, MAX_STEPS, state_dim)


def test_tag_groups():
    task = make_task("tag", n=3)
    env = _env(task)
    assert task.group_map(env) == {
        "adversary": ["adversary_0", "adversary_1", "adversary_2"],
        "agent": ["agent_0"],
    }
    obs_spec = task.observation_spec(env)
    assert tuple(obs_spec["adversary", "observation"].shape) == (3, 16)
    assert tuple(obs_spec["agent", "observation"].shape) == (1, 14)
    assert tuple(task.state_spec(env)["state"].shape) == (3 * 16 + 14,)


@pytest.mark.parametrize(
    ("name", "groups"),
    [
        ("speaker_listener", {"speaker": ["speaker_0"], "listener": ["listener_0"]}),
        ("reference", {"agents": ["agent_0", "agent_1"]}),
    ],
)
def test_two_agent_tasks_ignore_n(name, groups):
    with pytest.warns(UserWarning, match="игнорируется"):
        task = make_task(name, n=5)
    env = _env(task)
    assert task.group_map(env) == groups
    assert sum(len(a) for a in groups.values()) == 2
    env.rollout(3)


def test_state_is_concat_of_observations():
    task = make_task("tag", n=3)
    td = _env(task).reset()
    expected = torch.cat(
        [td["adversary", "observation"].flatten(-2), td["agent", "observation"].flatten(-2)], -1
    )
    assert torch.equal(td["state"], expected)


@pytest.mark.parametrize("name", ["speaker_listener", "reference"])
def test_goals_differ_per_env(name):
    """Батч 240 сред: цели различаются; батч 100 (оценка): встречаются все 3 цели."""
    task = make_task(name)
    for num_envs in (240, 100):
        env = _env(task, num_envs=num_envs, seed=1)
        env.reset()
        goals = scenario_of(env).goal_idx.reshape(num_envs, -1)
        for col in range(goals.shape[1]):
            assert set(goals[:, col].tolist()) == {0, 1, 2}
    # после сброса (новый эпизод) цели выбираются заново
    before = scenario_of(env).goal_idx.clone()
    env.rollout(MAX_STEPS)
    env.reset()
    assert not torch.equal(before, scenario_of(env).goal_idx)


def test_speaker_observes_own_goal_color():
    task = make_task("speaker_listener")
    env = _env(task, num_envs=50)
    td = env.reset()
    sc = scenario_of(env)
    assert torch.allclose(td["speaker", "observation"][:, 0], sc.colors[sc.goal_idx])


@pytest.mark.parametrize("name", ["speaker_listener", "reference"])
def test_partial_reset_keeps_other_envs(name):
    """Сброс одной среды (env_index) не меняет цели, позиции и наблюдения остальных.

    Наблюдения остальных сред пересчитываются сценарием напрямую: TorchRL при частичном
    сбросе возвращает значимые наблюдения только для сброшенных сред (у остальных — нули,
    сборщик берёт их с предыдущего шага; проверено и на исходном simple_spread).
    """
    from tensordict import TensorDict

    env = _env(make_task(name), num_envs=8, seed=3)
    td = env.reset()
    for _ in range(5):
        td = env.step(env.rand_action(td))["next"]
    sc = scenario_of(env)
    agents = sc.world.agents
    goals_before = sc.goal_idx.clone()
    pos_before = torch.stack([a.state.pos for a in agents + sc.world.landmarks], 1).clone()
    obs_before = [sc.observation(a).clone() for a in agents]
    mask = torch.zeros(8, 1, dtype=torch.bool)
    mask[3] = True
    after = env.reset(TensorDict({"_reset": mask}, batch_size=[8]))
    keep = torch.arange(8) != 3
    assert torch.equal(sc.goal_idx[keep], goals_before[keep])
    pos_after = torch.stack([a.state.pos for a in agents + sc.world.landmarks], 1)
    assert torch.equal(pos_after[keep], pos_before[keep])
    assert not torch.equal(pos_after[3], pos_before[3])  # сброшенная среда изменилась
    for a, obs in zip(agents, obs_before, strict=True):
        assert torch.equal(sc.observation(a)[keep], obs[keep])
    group = next(iter(make_task(name).group_map(env)))
    assert after[group, "observation"][3].abs().sum() > 0  # у сброшенной среды наблюдение есть


def test_speaker_color_and_reward_refer_to_same_goal():
    """На каждом шаге в каждой среде: цвет у говорящего и награда — про один ориентир."""
    from marl.scenarios.goals import SPEAKER_LISTENER_COLORS

    colors = torch.tensor(SPEAKER_LISTENER_COLORS)
    env = _env(make_task("speaker_listener"), num_envs=64, seed=5)
    td = env.reset()
    sc = scenario_of(env)
    for _ in range(2 * MAX_STEPS):  # два эпизода: проверка и после автосброса
        goal_from_color = torch.cdist(td["speaker", "observation"][:, 0], colors).argmin(-1)
        assert torch.equal(goal_from_color, sc.goal_idx)
        td = env.step(env.rand_action(td))
        lms = torch.stack([lm.state.pos for lm in sc.world.landmarks], 1)
        goal_pos = lms[torch.arange(64), goal_from_color]
        dist = torch.linalg.vector_norm(sc.world.agents[1].state.pos - goal_pos, dim=-1)
        expected = -2 * dist  # награда VMAS: -len(agents) * dist
        for g in ("speaker", "listener"):
            assert torch.allclose(td["next", g, "reward"][:, 0, 0], expected)
        td = step_mdp(td)
        if bool(td["done"].all()):
            td = env.reset()


def test_speaker_movement_has_no_effect():
    """Действие говорящего = 9 движений × 3 символа; движение ни на что не влияет."""
    task = make_task("speaker_listener")
    traj = []
    for move_seed in (1, 2):
        env = _env(task, num_envs=8, seed=0)
        td = env.reset()
        sc = scenario_of(env)
        speaker_pos0 = sc.world.agents[0].state.pos.clone()
        gen_common, gen_move = (
            torch.Generator().manual_seed(0),
            torch.Generator().manual_seed(move_seed),
        )
        out = []
        for _ in range(MAX_STEPS):
            symbol = torch.randint(0, 3, (8, 1), generator=gen_common)
            move = torch.randint(0, 9, (8, 1), generator=gen_move)
            td["speaker", "action"] = move * 3 + symbol  # символ = a % 3 (разложение VMAS)
            td["listener", "action"] = torch.randint(0, 9, (8, 1), generator=gen_common)
            td = env.step(td)
            out.append((td["next", "listener", "observation"], td["next", "listener", "reward"]))
            td = td["next"]
        assert torch.equal(sc.world.agents[0].state.pos, speaker_pos0)  # говорящий стоит
        traj.append(out)
    for (obs_a, rew_a), (obs_b, rew_b) in zip(*traj, strict=True):
        assert torch.equal(obs_a, obs_b) and torch.equal(rew_a, rew_b)


def test_task_properties_and_pickle():
    task = make_task("spread", n=3)
    assert task.supports_discrete_actions() and not task.supports_continuous_actions()
    assert task.max_steps(None) == MAX_STEPS
    restored = pickle.loads(pickle.dumps(task))  # BenchMARL сохраняет задачу в config.pkl
    assert restored.name == "SPREAD" and restored.config == task.config


def test_unknown_task_and_params():
    with pytest.raises(ValueError):
        make_task("pong")
    with pytest.raises(ValueError):
        make_task("spread", n=3, foo=1)


@pytest.mark.parametrize(
    ("name", "groups"), [("spread", ["agents"]), ("tag", ["adversary", "agent"])]
)
def test_reward_norm_keeps_raw_reward(name, groups):
    """Нормировка награды (этап 3e): исходная награда в RAW_REWARD_KEY, метрики — по ней."""
    from torchrl.envs import Compose, TransformedEnv

    from marl.metrics import _return
    from marl.tasks import RAW_REWARD_KEY

    torch.manual_seed(0)
    task = make_task(name, n=3)
    base = _env(task, num_envs=8)
    env = TransformedEnv(base, Compose(*task.get_env_transforms(base)))
    td = env.rollout(30)
    for g in groups:
        raw, norm = td["next", g, RAW_REWARD_KEY], td["next", g, "reward"]
        assert raw.shape == norm.shape
        torch.testing.assert_close(_return(td, g), raw.squeeze(-1).sum(1).mean(-1))
    if name == "spread":  # плотная награда: нормированная заметно ближе к нулю, чем исходная
        raw, norm = td["next", "agents", RAW_REWARD_KEY], td["next", "agents", "reward"]
        assert float(raw.mean()) < -1.0 and abs(float(norm[:, 10:].mean())) < 1.0
