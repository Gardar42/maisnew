"""Тесты 4–5: обучаемый канал связи в spread и абляция сообщений (батч сред VMAS)."""

import pytest
import torch

from marl.comm import DEFAULT_VOCAB, ablate, split_action
from marl.evaluate import scenario_of
from marl.tasks import make_task

B, N, K = 8, 3, DEFAULT_VOCAB


def _env(task, num_envs=B, seed=0):
    return task.get_env_fun(num_envs=num_envs, continuous_actions=False, seed=seed, device="cpu")()


def _slots(obs: torch.Tensor) -> torch.Tensor:
    """Сообщения в наблюдении spread со связью: ``[B, N, N - 1, K]``."""
    return obs[..., 14:].reshape(*obs.shape[:-1], N - 1, K)


def test_spread_comm_spaces():
    task = make_task("spread", n=N, comm="learned")
    env = _env(task)
    assert task.action_spec(env)["agents", "action"].space.n == 9 * K
    assert tuple(task.observation_spec(env)["agents", "observation"].shape) == (N, 14 + 2 * K)
    assert tuple(task.state_spec(env)["state"].shape) == (N * (14 + 2 * K),)


def test_action_split_matches_vmas():
    """Символ = a % K попадает в ``action.c``, движение = a // K — как в обычном spread."""
    comm_env = _env(make_task("spread", n=N, comm="learned"), seed=3)
    plain_env = _env(make_task("spread", n=N), seed=3)
    td_c, td_p = comm_env.reset(), plain_env.reset()
    flat = torch.randint(0, 9 * K, (B, N))
    move, symbol = split_action(flat, K)
    td_c["agents", "action"] = flat
    td_p["agents", "action"] = move
    comm_env.step(td_c)
    plain_env.step(td_p)
    agents_c = scenario_of(comm_env).world.agents
    agents_p = scenario_of(plain_env).world.agents
    for i in range(N):
        assert torch.equal(agents_c[i].action.c.argmax(-1), symbol[:, i])
        assert torch.allclose(agents_c[i].action.u, agents_p[i].action.u)


def test_message_routing_next_step():
    """Символ агента i на шаге t — в слоте агента j на шаге t+1; своего нет; сначала нули."""
    env = _env(make_task("spread", n=N, comm="learned"))
    td = env.reset()
    assert torch.all(_slots(td["agents", "observation"]) == 0)
    for _ in range(3):
        flat = torch.randint(0, 9 * K, (B, N))
        symbol = flat % K
        td["agents", "action"] = flat
        td = env.step(td)["next"]
        slots = _slots(td["agents", "observation"])  # [B, N(получатель), N-1, K]
        for j in range(N):
            senders = [i for i in range(N) if i != j]
            for slot, i in enumerate(senders):
                assert torch.equal(slots[:, j, slot].argmax(-1), symbol[:, i])
                assert torch.all(slots[:, j, slot].sum(-1) == 1)


def test_messages_zero_after_reset():
    env = _env(make_task("spread", n=N, comm="learned"))
    td = env.reset()
    td["agents", "action"] = torch.randint(0, 9 * K, (B, N))
    env.step(td)
    td = env.reset()
    assert torch.all(_slots(td["agents", "observation"]) == 0)


def test_ablate_functions():
    msgs = torch.nn.functional.one_hot(torch.randint(0, K, (B, N - 1)), K).float()
    assert torch.equal(ablate(msgs, "intact"), msgs)
    assert torch.all(ablate(msgs, "zero") == 0)
    rnd = ablate(msgs, "random")
    assert rnd.shape == msgs.shape
    assert torch.all(rnd.sum(-1) == 1) and set(rnd.unique().tolist()) <= {0.0, 1.0}
    with pytest.raises(ValueError):
        ablate(msgs, "bogus")


@pytest.mark.parametrize("mode", ["intact", "random", "zero"])
def test_spread_ablation_in_env(mode):
    env = _env(make_task("spread", n=N, comm="learned", comm_eval_mode=mode), num_envs=200)
    td = env.reset()
    flat = torch.randint(0, 9 * K, (200, N))
    td["agents", "action"] = flat
    slots = _slots(env.step(td)["next", "agents", "observation"])
    if mode == "zero":
        assert torch.all(slots == 0)
    else:
        assert torch.all(slots.sum(-1) == 1)
        sent = (flat % K)[:, 1]  # символ агента 1 в первом слоте агента 0
        same = slots[:, 0, 0].argmax(-1) == sent
        assert same.all() if mode == "intact" else not same.all()


@pytest.mark.parametrize(("name", "group", "n_act"), [("speaker_listener", "speaker", 27),
                                                       ("reference", "agents", 90)])  # fmt: skip
def test_builtin_ablation_replaces_symbol(name, group, n_act):
    for mode in ("intact", "random"):
        env = _env(make_task(name, comm_eval_mode=mode), num_envs=200, seed=1)
        td = env.reset()
        for g, spec in env.full_action_spec.items():
            td[g, "action"] = spec["action"].rand()
        n_ag = td[group, "action"].shape[-1]
        td[group, "action"] = torch.randint(0, n_act, (200, n_ag))
        env.step(td)
        speaker = next(a for a in scenario_of(env).world.agents if not a.silent)
        idx = scenario_of(env).world.agents.index(speaker)
        sent = td[group, "action"][:, idx if group == "agents" else 0] % (n_act // 9)
        got = speaker.state.c
        assert torch.all(got.sum(-1) == 1)
        same = got.argmax(-1) == sent
        assert same.all() if mode == "intact" else not same.all()


def test_no_ablation_without_comm():
    with pytest.raises(ValueError):
        make_task("tag", n=3, comm_eval_mode="random")
