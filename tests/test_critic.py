"""Тест 7: вход критика IPPO — локальное наблюдение, MAPPO — глобальное состояние.

Отдельно проверяется, что в tag критик хищников видит жертву, а в speaker_listener
критик говорящего видит наблюдение слушающего (не только цвет цели).
"""

import pytest
import torch

from marl.config import build_run_spec
from marl.train import build_experiment

# Наблюдения групп и размер state (inspect_envs.py, docs/dev_notes.md, раздел 9).
CASES = {
    "spread": ({"agents": 14}, 42),
    "tag": ({"adversary": 16, "agent": 14}, 62),
    "speaker_listener": ({"speaker": 3, "listener": 11}, 14),
    "reference": ({"agents": 21}, 42),
}
SMALL = {
    "on_policy_n_envs_per_worker": 2,
    "on_policy_collected_frames_per_batch": 50,
    "on_policy_minibatch_size": 50,
    "evaluation_episodes": 2,
}


def _critic_inputs(task, algo, tmp_path):
    spec = build_run_spec(task, algo, seed=0, n=3 if task in ("spread", "tag") else None)
    exp = build_experiment(spec, tmp_path / f"{task}_{algo}", SMALL)
    return {
        group: next(m.in_features for m in loss.critic_network.modules()
                    if isinstance(m, torch.nn.Linear))
        for group, loss in exp.losses.items()
    }  # fmt: skip


@pytest.mark.parametrize("task", list(CASES))
def test_critic_input_ippo_local_mappo_global(task, tmp_path):
    obs, state_dim = CASES[task]
    ippo = _critic_inputs(task, "ippo", tmp_path)
    mappo = _critic_inputs(task, "mappo", tmp_path)
    assert ippo == obs  # IPPO: только своё наблюдение
    assert mappo == dict.fromkeys(obs, state_dim)  # MAPPO: глобальное состояние
    for group in obs:
        assert mappo[group] > ippo[group]


def test_predator_critic_sees_prey_and_speaker_critic_sees_listener(tmp_path):
    tag = _critic_inputs("tag", "mappo", tmp_path)
    # state = 3 хищника × 16 + жертва 14: вход больше суммы наблюдений одних хищников
    assert tag["adversary"] == 3 * 16 + 14 > 3 * 16
    sl = _critic_inputs("speaker_listener", "mappo", tmp_path)
    # говорящий: цвет цели (3) + наблюдение слушающего (скорость 2, ориентиры 6, связь 3)
    assert sl["speaker"] == 3 + 11


@pytest.mark.parametrize("task", list(CASES))
def test_mappo_as_critic_is_state_plus_own_obs(task, tmp_path):
    obs, state_dim = CASES[task]
    mappo_as = _critic_inputs(task, "mappo_as", tmp_path)
    assert mappo_as == {g: state_dim + d for g, d in obs.items()}


def test_mappo_as_values_differ_between_agents(tmp_path):
    spec = build_run_spec("spread", "mappo_as", seed=0, n=3)
    exp = build_experiment(spec, tmp_path / "as", SMALL)
    critic = exp.losses["agents"].critic_network
    device = next(critic.parameters()).device
    td = exp.test_env.reset().to(device)
    value = critic(td)["agents", "state_value"]
    assert value.shape[-2:] == (3, 1)
    assert not torch.allclose(value[..., 0, :], value[..., 1, :])
