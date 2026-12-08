"""SQLite store for instances, results, campaigns and calibrated parameters.

SQLite keeps the infra dependency-free; DuckDB can attach the file directly
(``ATTACH 'dyneval.sqlite' (TYPE sqlite)``) for heavier analytics.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterable

from .types import AgentSpec, Invariance, RunResult, TaskInstance

SCHEMA = """
CREATE TABLE IF NOT EXISTS instances (
    instance_id TEXT PRIMARY KEY,
    plugin TEXT NOT NULL,
    seed_id TEXT NOT NULL,
    invariance TEXT NOT NULL,
    transforms TEXT NOT NULL,
    data_json TEXT NOT NULL,
    status TEXT NOT NULL,              -- pending | active | invalid | retired
    verify_json TEXT,
    exposures INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_inst_seed ON instances(seed_id);
CREATE INDEX IF NOT EXISTS idx_inst_status ON instances(status, invariance);

CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id TEXT PRIMARY KEY,
    name TEXT,
    agent_id TEXT,
    started_at REAL,
    finished_at REAL,
    config_json TEXT,
    summary_json TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id TEXT,
    phase TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    llm TEXT,
    scaffold TEXT,
    instance_id TEXT NOT NULL,
    seed_id TEXT NOT NULL,
    plugin TEXT NOT NULL,
    invariance TEXT NOT NULL,
    transforms TEXT NOT NULL,
    status TEXT NOT NULL,
    reward REAL,
    details_json TEXT,
    trajectory_json TEXT,
    audit_json TEXT,
    cost_usd REAL,
    tokens_in INTEGER,
    tokens_out INTEGER,
    wall_time_s REAL,
    instrument_hash TEXT,
    instrument_json TEXT,
    regrade_of INTEGER,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_res_agent ON results(agent_id, phase);
CREATE INDEX IF NOT EXISTS idx_res_campaign ON results(campaign_id);

CREATE TABLE IF NOT EXISTS pool_rounds (
    round INTEGER PRIMARY KEY,
    created_at REAL,
    retired INTEGER,
    report_json TEXT
);

-- Self-improvement loop (dyneval.rsi). ``tier_keys`` holds one row per task
-- content key (e.g. a base/benchmark/test-split triple): a key registered in one
-- tier can never be registered in another, so a sealed test split cannot be
-- served for training or selection.
CREATE TABLE IF NOT EXISTS tier_keys (
    key TEXT PRIMARY KEY,
    tier TEXT NOT NULL,
    instance_id TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS harness_versions (
    hash TEXT PRIMARY KEY,
    parent TEXT,
    round INTEGER,
    status TEXT NOT NULL,              -- incumbent | candidate | accepted | rejected | rolled_back
    frozen INTEGER NOT NULL DEFAULT 0,
    state_json TEXT NOT NULL,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS rsi_rounds (
    round INTEGER PRIMARY KEY,
    created_at REAL,
    record_json TEXT
);

CREATE TABLE IF NOT EXISTS fits (
    fit_id TEXT PRIMARY KEY,
    created_at REAL,
    meta_json TEXT
);
CREATE TABLE IF NOT EXISTS seed_params (
    seed_id TEXT PRIMARY KEY, a REAL, b REAL, b_se REAL, n_obs INTEGER,
    flags_json TEXT, fit_id TEXT
);
CREATE TABLE IF NOT EXISTS transform_params (
    name TEXT PRIMARY KEY, delta REAL, se REAL, n_obs INTEGER, fit_id TEXT
);
CREATE TABLE IF NOT EXISTS agent_params (
    agent_id TEXT PRIMARY KEY, theta REAL, se REAL, fit_id TEXT
);
CREATE TABLE IF NOT EXISTS component_params (
    kind TEXT, name TEXT, theta REAL, fit_id TEXT, PRIMARY KEY (kind, name)
);
"""


class Store:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()
        self.db.commit()

    def _migrate(self) -> None:
        cols = {r["name"] for r in self.db.execute("PRAGMA table_info(instances)")}
        # ``tier`` is NULL for instances built outside the self-improvement loop.
        if "tier" not in cols:
            self.db.execute("ALTER TABLE instances ADD COLUMN tier TEXT")
        if "round" not in cols:
            self.db.execute("ALTER TABLE instances ADD COLUMN round INTEGER")
        self.db.execute("CREATE INDEX IF NOT EXISTS idx_inst_tier ON instances(tier, status)")

    def close(self) -> None:
        self.db.close()

    # ---- instances -------------------------------------------------------------------
    def put_instance(self, inst: TaskInstance, status: str = "pending",
                     verify: dict | None = None, *, tier: str | None = None,
                     round_id: int | None = None) -> None:
        self.db.execute(
            "INSERT INTO instances(instance_id, plugin, seed_id, invariance, transforms, data_json,"
            " status, verify_json, exposures, created_at, tier, round) VALUES (?,?,?,?,?,?,?,?,0,?,?,?)"
            " ON CONFLICT(instance_id) DO UPDATE SET status=excluded.status,"
            " verify_json=COALESCE(excluded.verify_json, instances.verify_json),"
            " tier=COALESCE(instances.tier, excluded.tier), round=COALESCE(instances.round, excluded.round)",
            (inst.instance_id, inst.spec.plugin, inst.seed_id, inst.invariance.value,
             json.dumps(inst.transform_names), json.dumps(inst.to_dict()), status,
             json.dumps(verify) if verify is not None else None, inst.created_at, tier, round_id))
        self.db.commit()

    def instance_tier(self, instance_id: str) -> str | None:
        r = self.db.execute("SELECT tier FROM instances WHERE instance_id=?", (instance_id,)).fetchone()
        return r["tier"] if r else None

    def set_instance_tier(self, instance_id: str, tier: str) -> None:
        self.db.execute("UPDATE instances SET tier=? WHERE instance_id=?", (tier, instance_id))
        self.db.commit()

    # ---- tier keys (dyneval.rsi.tiers enforces the rules) ---------------------------
    def tier_of_key(self, key: str) -> str | None:
        r = self.db.execute("SELECT tier FROM tier_keys WHERE key=?", (key,)).fetchone()
        return r["tier"] if r else None

    def put_tier_key(self, key: str, tier: str, instance_id: str | None) -> None:
        self.db.execute("INSERT INTO tier_keys(key, tier, instance_id, created_at) VALUES (?,?,?,?)",
                        (key, tier, instance_id, time.time()))
        self.db.commit()

    def tier_keys(self, tiers: Iterable[str] | None = None) -> dict[str, str]:
        q, args = "SELECT key, tier FROM tier_keys", []
        if tiers is not None:
            t = list(tiers)
            q += f" WHERE tier IN ({','.join('?' * len(t))})"; args = t
        return {r["key"]: r["tier"] for r in self.db.execute(q, args)}

    # ---- harness versions and loop rounds ---------------------------------------------
    def put_harness(self, hash_: str, parent: str | None, round_id: int, status: str,
                    state: dict, frozen: bool = False) -> None:
        self.db.execute(
            "INSERT INTO harness_versions(hash, parent, round, status, frozen, state_json, created_at)"
            " VALUES (?,?,?,?,?,?,?) ON CONFLICT(hash) DO UPDATE SET status=excluded.status,"
            " frozen=MAX(harness_versions.frozen, excluded.frozen)",
            (hash_, parent, round_id, status, int(frozen), json.dumps(state, sort_keys=True), time.time()))
        self.db.commit()

    def harness(self, hash_: str) -> dict | None:
        r = self.db.execute("SELECT * FROM harness_versions WHERE hash=?", (hash_,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["state"] = json.loads(d.pop("state_json"))
        return d

    def harness_history(self) -> list[dict]:
        rows = self.db.execute("SELECT hash, parent, round, status, frozen FROM harness_versions"
                               " ORDER BY created_at, round")
        return [dict(r) for r in rows]

    def record_rsi_round(self, round_id: int, record: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO rsi_rounds VALUES (?,?,?)",
                        (round_id, time.time(), json.dumps(record, default=str)))
        self.db.commit()

    def rsi_rounds(self) -> list[dict]:
        return [json.loads(r["record_json"]) for r in
                self.db.execute("SELECT record_json FROM rsi_rounds ORDER BY round")]

    def set_instance_status(self, instance_id: str, status: str, verify: dict | None = None) -> None:
        self.db.execute("UPDATE instances SET status=?, verify_json=COALESCE(?, verify_json)"
                        " WHERE instance_id=?",
                        (status, json.dumps(verify) if verify is not None else None, instance_id))
        self.db.commit()

    def instances(self, *, plugin: str | None = None, status: str | None = "active",
                  invariance: Iterable[Invariance] | None = None,
                  max_exposures: int | None = None, tier: str | Iterable[str] | None = None,
                  round_id: int | None = None) -> list[tuple[TaskInstance, int]]:
        q = "SELECT data_json, exposures FROM instances WHERE 1=1"
        args: list[Any] = []
        if tier is not None:
            ts = [tier] if isinstance(tier, str) else list(tier)
            q += f" AND tier IN ({','.join('?' * len(ts))})"; args.extend(ts)
        if round_id is not None:
            q += " AND round=?"; args.append(round_id)
        if plugin:
            q += " AND plugin=?"; args.append(plugin)
        if status:
            q += " AND status=?"; args.append(status)
        if invariance is not None:
            inv = [i.value for i in invariance]
            q += f" AND invariance IN ({','.join('?' * len(inv))})"; args.extend(inv)
        if max_exposures is not None:
            q += " AND exposures < ?"; args.append(max_exposures)
        # Insertion order (rowid), not created_at: timestamps can tie on fast
        # machines, and the instance_id tie-break then reorders the pool, which
        # changes which items a campaign draws.
        q += " ORDER BY rowid"
        return [(TaskInstance.from_dict(json.loads(r["data_json"])), r["exposures"])
                for r in self.db.execute(q, args)]

    def get_instance(self, instance_id: str) -> TaskInstance | None:
        r = self.db.execute("SELECT data_json FROM instances WHERE instance_id=?", (instance_id,)).fetchone()
        return TaskInstance.from_dict(json.loads(r["data_json"])) if r else None

    def bump_exposure(self, instance_id: str) -> None:
        self.db.execute("UPDATE instances SET exposures = exposures + 1 WHERE instance_id=?", (instance_id,))
        self.db.commit()

    def retire_overexposed(self, max_exposures: int) -> int:
        """Retire generated variants served ``max_exposures`` times or more.
        Canonical items stay: they are the public originals (already fully
        exposed) and are needed as the paired baseline for contamination tests."""
        cur = self.db.execute("UPDATE instances SET status='retired' WHERE status='active' AND exposures >= ?"
                              " AND invariance != 'canonical'", (max_exposures,))
        self.db.commit()
        return cur.rowcount

    def last_round(self) -> int:
        r = self.db.execute("SELECT MAX(round) m FROM pool_rounds").fetchone()
        return int(r["m"]) if r and r["m"] is not None else 0

    def record_round(self, round_id: int, retired: int, report: dict) -> None:
        self.db.execute("INSERT OR REPLACE INTO pool_rounds VALUES (?,?,?,?)",
                        (round_id, time.time(), retired, json.dumps(report, default=str)))
        self.db.commit()

    def pool_stats(self) -> list[dict]:
        rows = self.db.execute(
            "SELECT plugin, invariance, status, COUNT(*) n, AVG(exposures) mean_exposure"
            " FROM instances GROUP BY plugin, invariance, status ORDER BY plugin, invariance, status")
        return [dict(r) for r in rows]

    # ---- results ---------------------------------------------------------------------
    def add_result(self, *, campaign_id: str | None, phase: str, agent: AgentSpec,
                   instance: TaskInstance, result: RunResult, audit: dict | None = None,
                   regrade_of: int | None = None) -> int:
        ti, to = result.trajectory.tokens()
        inst = result.instrument
        cur = self.db.execute(
            "INSERT INTO results(campaign_id, phase, agent_id, llm, scaffold, instance_id, seed_id, plugin,"
            " invariance, transforms, status, reward, details_json, trajectory_json, audit_json, cost_usd,"
            " tokens_in, tokens_out, wall_time_s, instrument_hash, instrument_json, regrade_of, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (campaign_id, phase, agent.agent_id, agent.llm, agent.scaffold, instance.instance_id,
             instance.seed_id, instance.spec.plugin, instance.invariance.value,
             json.dumps(instance.transform_names), result.status.value, result.reward,
             json.dumps(result.details, default=str), json.dumps(result.trajectory.to_dict(), default=str),
             json.dumps(audit or {}, default=str), result.trajectory.cost(), ti, to, result.wall_time_s,
             inst.hash if inst else None, json.dumps(inst.to_dict()) if inst else None,
             regrade_of, time.time()))
        self.db.commit()
        return int(cur.lastrowid)

    def results(self, **filters: Any) -> list[dict]:
        q = "SELECT * FROM results WHERE 1=1"
        args: list[Any] = []
        for k, v in filters.items():
            if v is None:
                continue
            if isinstance(v, (list, tuple, set)):
                v = list(v)
                q += f" AND {k} IN ({','.join('?' * len(v))})"; args.extend(v)
            else:
                q += f" AND {k}=?"; args.append(v)
        q += " ORDER BY id"
        out = []
        for r in self.db.execute(q, args):
            d = dict(r)
            d["transforms"] = tuple(json.loads(d["transforms"]))
            for k in ("details_json", "audit_json", "instrument_json"):
                d[k[:-5]] = json.loads(d[k]) if d[k] else {}
                del d[k]
            out.append(d)
        return out

    def trajectory(self, result_id: int) -> dict:
        r = self.db.execute("SELECT trajectory_json FROM results WHERE id=?", (result_id,)).fetchone()
        return json.loads(r["trajectory_json"]) if r and r["trajectory_json"] else {}

    # ---- campaigns -------------------------------------------------------------------
    def start_campaign(self, campaign_id: str, name: str, agent_id: str, config: dict) -> None:
        self.db.execute("INSERT INTO campaigns(campaign_id, name, agent_id, started_at, config_json)"
                        " VALUES (?,?,?,?,?)", (campaign_id, name, agent_id, time.time(),
                                                json.dumps(config, default=str)))
        self.db.commit()

    def finish_campaign(self, campaign_id: str, summary: dict) -> None:
        self.db.execute("UPDATE campaigns SET finished_at=?, summary_json=? WHERE campaign_id=?",
                        (time.time(), json.dumps(summary, default=str), campaign_id))
        self.db.commit()

    def campaigns(self, agent_id: str | None = None) -> list[dict]:
        q = "SELECT * FROM campaigns"
        args: list[Any] = []
        if agent_id:
            q += " WHERE agent_id=?"; args.append(agent_id)
        q += " ORDER BY started_at"
        out = []
        for r in self.db.execute(q, args):
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json") or "{}")
            d["summary"] = json.loads(d.pop("summary_json") or "{}")
            out.append(d)
        return out

    # ---- calibrated parameters ---------------------------------------------------------
    def save_fit(self, fit_id: str, *, seeds: dict, transforms: dict, agents: dict,
                 components: dict | None = None, meta: dict | None = None) -> None:
        c = self.db
        c.execute("INSERT OR REPLACE INTO fits(fit_id, created_at, meta_json) VALUES (?,?,?)",
                  (fit_id, time.time(), json.dumps(meta or {}, default=str)))
        for sid, p in seeds.items():
            c.execute("INSERT OR REPLACE INTO seed_params VALUES (?,?,?,?,?,?,?)",
                      (sid, p["a"], p["b"], p.get("b_se"), p.get("n_obs", 0),
                       json.dumps(p.get("flags", [])), fit_id))
        for name, p in transforms.items():
            c.execute("INSERT OR REPLACE INTO transform_params VALUES (?,?,?,?,?)",
                      (name, p["delta"], p.get("se"), p.get("n_obs", 0), fit_id))
        for aid, p in agents.items():
            c.execute("INSERT OR REPLACE INTO agent_params VALUES (?,?,?,?)",
                      (aid, p["theta"], p.get("se"), fit_id))
        for (kind, name), th in (components or {}).items():
            c.execute("INSERT OR REPLACE INTO component_params VALUES (?,?,?,?)", (kind, name, th, fit_id))
        c.commit()

    def seed_params(self) -> dict[str, dict]:
        return {r["seed_id"]: {"a": r["a"], "b": r["b"], "b_se": r["b_se"], "n_obs": r["n_obs"],
                               "flags": json.loads(r["flags_json"] or "[]")}
                for r in self.db.execute("SELECT * FROM seed_params")}

    def transform_params(self) -> dict[str, dict]:
        return {r["name"]: {"delta": r["delta"], "se": r["se"], "n_obs": r["n_obs"]}
                for r in self.db.execute("SELECT * FROM transform_params")}

    def agent_params(self) -> dict[str, dict]:
        return {r["agent_id"]: {"theta": r["theta"], "se": r["se"]}
                for r in self.db.execute("SELECT * FROM agent_params")}

    def component_params(self) -> dict[tuple[str, str], float]:
        return {(r["kind"], r["name"]): r["theta"] for r in self.db.execute("SELECT * FROM component_params")}
