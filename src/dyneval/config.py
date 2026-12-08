"""TOML configuration."""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .adaptive.cat import CATConfig
from .audit.campaign import CampaignConfig, ProbeConfig
from .perturb.pool import Recipe
from .plugin import EvalPlugin, make_plugin
from .types import AgentSpec


@dataclass
class PluginEntry:
    name: str
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class Config:
    root: Path
    store_path: Path
    work_dir: Path
    plugins: list[PluginEntry]
    agents: dict[str, AgentSpec]
    recipes: list[Recipe]
    variants_per_seed: int
    probe_recipes: list[Recipe]
    probes_per_seed: int
    pool_seed: int
    verify: bool
    secret_env: str
    campaign: CampaignConfig
    calibration: dict[str, Any]

    def make_plugins(self) -> dict[str, EvalPlugin]:
        out = {}
        for e in self.plugins:
            p = make_plugin(e.name, **e.options)
            out[p.name] = p
        return out


def _resolve(root: Path, v: Any) -> Any:
    if isinstance(v, dict):  # nested option tables, e.g. generator_options
        return {k: _resolve(root, x) for k, x in v.items()}
    if isinstance(v, str) and (v.startswith("./") or v.startswith("../")):
        return str((root / v).resolve())
    return v


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    root = path.parent
    d = tomllib.loads(path.read_text())
    store = d.get("store", {})
    plugins = []
    for p in d.get("plugins", []):
        opts = {k: _resolve(root, v) for k, v in (p.get("options") or {}).items()}
        plugins.append(PluginEntry(p["name"], opts))
    agents = {}
    for name, a in (d.get("agents") or {}).items():
        a = dict(a)
        a.setdefault("agent_id", name)
        agents[name] = AgentSpec.from_dict(a)
    pool = d.get("pool", {})
    camp = d.get("campaign", {})
    cfg = CampaignConfig(
        name=camp.get("name", "campaign"),
        cat=CATConfig.from_dict(d.get("cat")),
        probes=ProbeConfig.from_dict(d.get("probes")),
        slo=dict(d.get("slo") or {}),
        seed=int(camp.get("seed", 0)),
        max_exposures=pool.get("max_exposures"),
        aborted_counts_as_fail=bool(camp.get("aborted_counts_as_fail", True)),
    )
    return Config(
        root=root,
        store_path=Path(_resolve(root, store.get("path", "./dyneval.sqlite"))),
        work_dir=Path(_resolve(root, store.get("work_dir", "./runs"))),
        plugins=plugins, agents=agents,
        recipes=[Recipe.parse(r) for r in pool.get("recipes", [])],
        variants_per_seed=int(pool.get("variants_per_seed", 2)),
        probe_recipes=[Recipe.parse(r) for r in pool.get("probe_recipes", [])],
        probes_per_seed=int(pool.get("probes_per_seed", 1)),
        pool_seed=int(pool.get("seed", 0)),
        verify=bool(pool.get("verify", True)),
        secret_env=str(pool.get("secret_env", "DYNEVAL_POOL_SECRET")),
        campaign=cfg,
        calibration=dict(d.get("calibration") or {}),
    )
