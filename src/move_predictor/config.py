"""Project paths and event configuration."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ENGINE_DIR = DATA_DIR / "engine"
MODELS_DIR = PROJECT_ROOT / "models"
TOOLS_DIR = PROJECT_ROOT / "tools"
REPORTS_DIR = PROJECT_ROOT / "reports"


@dataclass(frozen=True)
class EventConfig:
    id: str
    name: str
    tier: int
    fide_tc: str
    split: str
    base_s: int
    increment_s: int
    rounds: tuple[str, ...] | None = None
    max_rounds: int | None = None

    @property
    def raw_dir(self) -> Path:
        return RAW_DIR / self.id


def load_events(path: Path | None = None) -> list[EventConfig]:
    """Load the curated broadcast events from configs/events.toml."""
    path = path or CONFIG_DIR / "events.toml"
    with path.open("rb") as f:
        doc = tomllib.load(f)

    events: list[EventConfig] = []
    for raw in doc.get("events", []):
        events.append(_event_from_dict(raw))
    if not events:
        raise ValueError(f"No events configured in {path}")
    return events


def _event_from_dict(raw: dict[str, Any]) -> EventConfig:
    split = raw["split"]
    if split not in {"train", "test"}:
        raise ValueError(f"Unknown split {split!r} for event {raw.get('id')}")
    if raw["increment_s"] < 0 or raw["base_s"] <= 0:
        raise ValueError(f"Invalid time control for event {raw.get('id')}")
    rounds = raw.get("rounds")
    return EventConfig(
        id=raw["id"],
        name=raw["name"],
        tier=int(raw["tier"]),
        fide_tc=raw["fide_tc"],
        split=split,
        base_s=int(raw["base_s"]),
        increment_s=int(raw["increment_s"]),
        rounds=tuple(rounds) if rounds else None,
        max_rounds=int(raw["max_rounds"]) if raw.get("max_rounds") else None,
    )
