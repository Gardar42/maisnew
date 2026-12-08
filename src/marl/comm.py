"""Режимы связи и абляции сообщений (общие функции для сценариев и оценки).

Связь — встроенная коммуникация VMAS: при ``silent=False`` и ``world.dim_c = K`` дискретное
действие агента — плоский индекс ``движение * K + символ`` (``Discrete(9 * K)``), VMAS
раскладывает его в ``Environment._set_action`` и в конце ``World.step`` кладёт one-hot
символа в ``agent.state.c``. Поэтому символ, выбранный на шаге t, виден в наблюдении,
которое возвращает этот же шаг, то есть используется при выборе действия на шаге t+1.

Абляция применяется только при оценке:

* ``intact`` — сообщения как при обучении;
* ``random`` — полученные сообщения заменяются равномерно случайными символами (one-hot);
* ``zero`` — полученные сообщения заменяются нулями.
"""

from __future__ import annotations

import torch
from torch import Tensor

COMM_EVAL_MODES: tuple[str, ...] = ("intact", "random", "zero")
BUILTIN_EVAL_MODES: tuple[str, ...] = ("intact", "random")
DEFAULT_VOCAB: int = 4  # размер словаря обучаемого канала в spread (comm_vocab)
N_MOVES: int = 9  # дискретное движение VMAS: сетка 3 × 3


def check_mode(mode: str, allowed: tuple[str, ...] = COMM_EVAL_MODES) -> str:
    """Проверяет режим абляции и возвращает его."""
    if mode not in allowed:
        raise ValueError(f"Режим абляции {mode!r} недопустим, ожидается один из {allowed}")
    return mode


def split_action(flat: Tensor, vocab: int) -> tuple[Tensor, Tensor]:
    """Раскладывает плоский индекс действия на движение и символ (как VMAS).

    Args:
        flat: индексы действий ``Discrete(9 * vocab)``.
        vocab: размер словаря.

    Returns:
        ``(движение, символ)``: ``flat // vocab`` и ``flat % vocab``.
    """
    return flat // vocab, flat % vocab


def random_one_hot(shape: tuple[int, ...], vocab: int, device: torch.device | str) -> Tensor:
    """Равномерно случайные one-hot символы формы ``[*shape, vocab]``."""
    idx = torch.randint(0, vocab, shape, device=device)
    return torch.nn.functional.one_hot(idx, vocab).float()


def ablate(messages: Tensor, mode: str) -> Tensor:
    """Применяет абляцию к полученным сообщениям ``[..., vocab]`` (one-hot или нули).

    Args:
        messages: сообщения, последняя ось — словарь.
        mode: ``intact`` | ``random`` | ``zero``.

    Returns:
        Сообщения после абляции той же формы.
    """
    check_mode(mode)
    if mode == "intact":
        return messages
    if mode == "zero":
        return torch.zeros_like(messages)
    return random_one_hot(tuple(messages.shape[:-1]), messages.shape[-1], messages.device)
