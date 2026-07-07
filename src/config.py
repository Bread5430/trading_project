"""Configuration loading for the Sector Ensemble Predictor.

Loads ``config/universe.yaml`` and ``config/settings.yaml`` into a small typed
container and resolves all filesystem paths relative to the project root so the
same code runs from any working directory (dev laptop or Raspberry Pi).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


@dataclass(frozen=True)
class Region:
    name: str
    timezone: str
    open: str
    close: str
    sectors: Dict[str, str]  # sector name -> ticker


@dataclass
class Config:
    universe: Dict[str, Any]
    settings: Dict[str, Any]

    # ---- convenience accessors -------------------------------------------------
    @property
    def regions(self) -> List[Region]:
        out: List[Region] = []
        for name, spec in self.universe["regions"].items():
            out.append(
                Region(
                    name=name,
                    timezone=spec["timezone"],
                    open=spec["open"],
                    close=spec["close"],
                    sectors=dict(spec["sectors"]),
                )
            )
        return out

    def region(self, name: str) -> Region:
        for r in self.regions:
            if r.name == name:
                return r
        raise KeyError(f"Unknown region: {name}")

    def all_tickers(self) -> Dict[str, str]:
        """Return {ticker: "REGION/Sector"} for every configured instrument."""
        out: Dict[str, str] = {}
        for r in self.regions:
            for sector, ticker in r.sectors.items():
                out[ticker] = f"{r.name}/{sector}"
        return out

    @property
    def class_names(self) -> List[str]:
        return list(self.settings["classes"])

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def enabled_families(self) -> List[str]:
        return [name for name, on in self.settings["families"].items() if on]

    # ---- path helpers ----------------------------------------------------------
    def _path(self, key: str) -> Path:
        raw = Path(self.settings["paths"][key])
        return raw if raw.is_absolute() else (PROJECT_ROOT / raw)

    @property
    def data_dir(self) -> Path:
        return self._path("data_dir")

    @property
    def cache_dir(self) -> Path:
        return self._path("cache_dir")

    @property
    def models_dir(self) -> Path:
        return self._path("models_dir")

    @property
    def db_path(self) -> Path:
        return self._path("db_path")

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.cache_dir, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@lru_cache(maxsize=1)
def load_config() -> Config:
    universe = _load_yaml(CONFIG_DIR / "universe.yaml")
    settings = _load_yaml(CONFIG_DIR / "settings.yaml")
    cfg = Config(universe=universe, settings=settings)
    cfg.ensure_dirs()
    return cfg
