from __future__ import annotations

from typing import Dict, Type, TYPE_CHECKING

if TYPE_CHECKING:
    from ht_infer.algorithms.base import Algorithm  # noqa: F401


_REGISTRY: Dict[str, Type["Algorithm"]] = {}


def register_algorithm(name: str, algorithm_cls: Type["Algorithm"]) -> None:
    if name in _REGISTRY:
        raise ValueError(f"Algorithm already registered: {name}")
    _REGISTRY[name] = algorithm_cls


def get_algorithm(name: str) -> Type["Algorithm"]:
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "<none>"
        raise KeyError(f"Unknown algorithm: {name}. Available algorithms: {available}")
    return _REGISTRY[name]


def create_algorithm(name: str) -> "Algorithm":
    return get_algorithm(name)()
