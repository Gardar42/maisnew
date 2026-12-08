"""Собственные сценарии VMAS (наследники сценариев ``vmas.scenarios.mpe``)."""

from marl.scenarios.goals import ReferenceScenario, SpeakerListenerScenario
from marl.scenarios.spread_comm import SpreadCommScenario

__all__ = ["ReferenceScenario", "SpeakerListenerScenario", "SpreadCommScenario"]
