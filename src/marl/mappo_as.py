"""MAPPO с агент-специфичным входом критика (вариант «AS» из статьи Yu et al. о MAPPO).

В BenchMARL 1.5.2 (``benchmarl/algorithms/mappo.py``, ``get_critic``) при заданном глобальном
``state`` и ``share_param_critic=True`` критик считает одно значение V(state) на группу и
копирует его всем агентам группы; при общей награде (spread) преимущество у всех агентов
одинаковое. Здесь вход критика агента i — ``[state, собственное наблюдение агента i]``,
поэтому значение и преимущество у агентов свои. Остальное (актор, лосс, гиперпараметры)
не меняется: класс наследует ``Mappo`` и переопределяет только ``get_critic``.
"""

from __future__ import annotations

from dataclasses import dataclass

from benchmarl.algorithms import Mappo, MappoConfig
from benchmarl.algorithms.common import Algorithm
from tensordict.nn import TensorDictModule, TensorDictSequential
from torchrl.data import Composite, Unbounded

CRITIC_STATE_KEY = "critic_state"


class MappoAs(Mappo):
    """MAPPO, у которого вход критика агента — глобальное состояние + своё наблюдение."""

    def get_critic(self, group: str) -> TensorDictModule:
        """Критик ``V_i([state, o_i])`` с общими параметрами внутри группы."""
        if self.state_spec is None:
            return super().get_critic(group)
        n_agents = len(self.group_map[group])
        (state_key,) = self.state_spec.keys(True, True)
        state_dim = self.state_spec[state_key].shape[-1]

        group_obs = self.observation_spec[group].clone().to(self.device)
        group_obs.set(
            CRITIC_STATE_KEY,
            Unbounded(shape=(n_agents, state_dim), device=self.device),
        )
        critic_input_spec = Composite({group: group_obs})
        critic_output_spec = Composite(
            {group: Composite({"state_value": Unbounded(shape=(n_agents, 1))}, shape=(n_agents,))}
        )
        broadcast = TensorDictModule(
            lambda s: s.unsqueeze(-2).expand(*s.shape[:-1], n_agents, s.shape[-1]),
            in_keys=[state_key],
            out_keys=[(group, CRITIC_STATE_KEY)],
        )
        value_module = self.critic_model_config.get_model(
            input_spec=critic_input_spec,
            output_spec=critic_output_spec,
            n_agents=n_agents,
            centralised=False,  # каждый агент — со своим входом, без склейки по агентам
            input_has_agent_dim=True,
            agent_group=group,
            share_params=self.share_param_critic,
            device=self.device,
            action_spec=self.action_spec,
        )
        return TensorDictSequential(broadcast, value_module)


@dataclass
class MappoAsConfig(MappoConfig):
    """Конфиг :class:`MappoAs` (те же поля, что у ``MappoConfig``)."""

    @staticmethod
    def associated_class() -> type[Algorithm]:
        """Класс алгоритма."""
        return MappoAs
