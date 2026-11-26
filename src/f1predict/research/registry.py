"""Tiny component registry so a pipeline stage can be swapped from config."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Component:
    kind: str
    name: str
    fn: Callable | None
    available: bool
    description: str


class ComponentUnavailable(RuntimeError):
    pass


_REGISTRY: dict[str, dict[str, Component]] = {
    "cleaner": {},
    "feature": {},
    "plot": {},
    "validator": {},
    "paper": {},
}


def register(kind: str, name: str, *, available: bool = True, description: str = ""):
    def deco(fn):
        if kind not in _REGISTRY:
            raise ValueError(f"Unknown component kind {kind!r}")
        _REGISTRY[kind][name] = Component(kind, name, fn, available, description)
        return fn

    return deco


def resolve(kind: str, name: str) -> Component:
    if kind not in _REGISTRY:
        raise KeyError(f"Unknown component kind {kind!r}")
    component = _REGISTRY[kind].get(name)
    if component is None:
        options = ", ".join(sorted(_REGISTRY[kind])) or "(none)"
        raise KeyError(f"Unknown {kind} {name!r}; available: {options}")
    if not component.available or component.fn is None:
        raise ComponentUnavailable(
            f"{kind} {name!r} is registered but not implemented yet "
            f"({component.description})."
        )
    return component


def list_components() -> dict[str, list[dict]]:
    return {
        kind: [
            {
                "name": c.name,
                "available": c.available,
                "description": c.description,
            }
            for c in sorted(comps.values(), key=lambda x: x.name)
        ]
        for kind, comps in _REGISTRY.items()
    }
