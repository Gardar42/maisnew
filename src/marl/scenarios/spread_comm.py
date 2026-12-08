"""spread с обучаемым каналом связи на встроенной коммуникации VMAS.

Отличия от ``vmas.scenarios.mpe.simple_spread``: мир с ``dim_c = comm_vocab``, агенты
``silent=False`` (действие ``Discrete(9 * comm_vocab)``), к наблюдению агента добавлены
сообщения остальных агентов (``state.c``, one-hot) в порядке номеров, без собственного:
длина ``(N - 1) * comm_vocab``. После сброса ``state.c`` — нули (``AgentState._reset``).
Награда, физика и раскладка остальной части наблюдения совпадают с VMAS.
"""

from __future__ import annotations

import torch
from torch import Tensor
from vmas.scenarios.mpe import simple_spread
from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.utils import Color, ScenarioUtils

from marl.comm import DEFAULT_VOCAB, ablate, check_mode


class SpreadCommScenario(simple_spread.Scenario):
    """simple_spread со связью; ``comm_eval_mode`` задаёт абляцию полученных сообщений."""

    def make_world(self, batch_dim: int, device: torch.device, **kwargs) -> World:
        """Мир как в ``simple_spread``, но с ``dim_c`` и говорящими агентами."""
        n_agents = kwargs.pop("n_agents", 3)
        self.obs_agents = kwargs.pop("obs_agents", True)
        self.vocab = int(kwargs.pop("comm_vocab", DEFAULT_VOCAB))
        self.comm_eval_mode = check_mode(kwargs.pop("comm_eval_mode", "intact"))
        ScenarioUtils.check_kwargs_consumed(kwargs)

        world = World(batch_dim=batch_dim, device=device, dim_c=self.vocab)
        for i in range(n_agents):
            world.add_agent(
                Agent(
                    name=f"agent_{i}",
                    collide=True,
                    silent=False,
                    shape=Sphere(radius=0.15),
                    color=Color.BLUE,
                )
            )
        for i in range(n_agents):
            world.add_landmark(Landmark(name=f"landmark {i}", collide=False, color=Color.BLACK))
        return world

    def received(self, agent: Agent) -> Tensor:
        """Сообщения остальных агентов ``[batch, N - 1, vocab]`` после абляции."""
        msgs = torch.stack([o.state.c for o in self.world.agents if o is not agent], dim=1)
        return ablate(msgs, self.comm_eval_mode)

    def observation(self, agent: Agent) -> Tensor:
        """``[pos, vel, landmark_rel, other_rel, сообщения остальных]``."""
        return torch.cat([super().observation(agent), self.received(agent).flatten(1)], dim=-1)
