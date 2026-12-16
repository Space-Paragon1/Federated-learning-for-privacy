"""YAML <-> dataclass configuration with strict key checking.

Configs mirror :class:`fedpriv.fl.trainer.FLConfig` exactly, so a typo such as
``noise_multipler`` fails loudly instead of being silently ignored.
"""
from __future__ import annotations

import dataclasses
import typing
from pathlib import Path
from typing import Any

import yaml

from fedpriv.fl.trainer import FLConfig


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise ValueError(f"Unknown key(s) for {cls.__name__}: {sorted(unknown)}. "
                         f"Valid keys: {sorted(names)}")
    kwargs = {}
    for key, value in data.items():
        hint = hints[key]
        if dataclasses.is_dataclass(hint) and isinstance(value, dict):
            kwargs[key] = from_dict(hint, value)
        else:
            kwargs[key] = value
    return cls(**kwargs)


def load_config(path: Path | str) -> FLConfig:
    data = yaml.safe_load(Path(path).read_text()) or {}
    return from_dict(FLConfig, data)


def set_dotted(cfg: Any, dotted: str, value: Any) -> None:
    """Set e.g. ``dp.noise_multiplier`` on a nested dataclass, coercing the type."""
    *parents, leaf = dotted.split(".")
    obj = cfg
    for p in parents:
        obj = obj[p] if isinstance(obj, dict) else getattr(obj, p)
    if isinstance(obj, dict):            # free-form kwargs, e.g. aggregator_kwargs.n_byzantine
        obj[leaf] = yaml.safe_load(value) if isinstance(value, str) else value
        return
    if not hasattr(obj, leaf):
        raise ValueError(f"Unknown config key '{dotted}'")
    current = getattr(obj, leaf)
    if isinstance(value, str):
        value = yaml.safe_load(value)   # "0.1" -> 0.1, "true" -> True, "null" -> None
    if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    setattr(obj, leaf, value)


def dump_config(cfg: FLConfig) -> str:
    return yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False)
