"""Backend interface: anything that can turn CellGemma prompts into text."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

from ..constants import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
)


@dataclass
class SamplingConfig:
    """Sampling settings. Defaults match Google's evaluation setup."""

    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS
    seed: int | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.max_new_tokens <= 12288:
            raise ValueError("max_new_tokens must be between 1 and 12,288 (16K context minus ~4.3K prompt).")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0 (0 = greedy, only for benchmarking).")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Generation:
    text: str
    completion_tokens: int | None = None
    finish_reason: str | None = None
    seed: int | None = None  # known per-sample seed, if sent separately


@runtime_checkable
class Backend(Protocol):
    """A text generator for CellGemma.

    ``prompts`` are *unwrapped* CellGemma prompts (output of ``prompts.build_prompt``);
    each backend applies the Gemma 4 turn wrapper (or relies on the server's chat
    template) itself. Returns one list of ``n`` generations per prompt.
    """

    name: str

    def generate(self, prompts: list[str], n: int, sampling: SamplingConfig) -> list[list[Generation]]: ...

    def describe(self) -> dict[str, Any]: ...
