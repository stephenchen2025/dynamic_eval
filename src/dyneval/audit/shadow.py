"""Shadow evaluation over logged real cases.

A candidate agent replays real inputs that the incumbent already handled, and
the two outcomes are compared pairwise. For agents that act, shadowing must
duplicate observation and decision but not authority: ``AgentSpec.shadow`` is
set so plugins withhold write-capable credentials and route side effects to a
sandbox. There is no peer-reviewed shadow-deployment methodology for agents
yet (see docs/LITERATURE.md), so this module keeps the statistics simple and
conservative: paired win/tie/loss with an exact sign test, plus the list of
cases the candidate lost for triage.
"""
from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

from scipy import stats

from ..plugin import EvalPlugin
from ..store import Store
from ..types import AgentSpec, RunResult, Status, TaskInstance


@dataclass
class ShadowCase:
    case_id: str
    plugin: str
    payload: dict[str, Any]
    incumbent_reward: float | None = None
    incumbent_agent: str | None = None
    created_at: float = field(default_factory=time.time)

    @classmethod
    def from_dict(cls, d: dict) -> "ShadowCase":
        return cls(case_id=str(d["case_id"]), plugin=d["plugin"], payload=d.get("payload", {}),
                   incumbent_reward=d.get("incumbent_reward"), incumbent_agent=d.get("incumbent_agent"),
                   created_at=float(d.get("created_at", time.time())))


class JsonlShadowSource:
    """Reads cases from one JSONL file or every ``*.jsonl`` in a directory."""

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def cases(self, since: float | None = None) -> Iterator[ShadowCase]:
        files = sorted(self.path.glob("*.jsonl")) if self.path.is_dir() else [self.path]
        for f in files:
            for line in f.read_text().splitlines():
                if line.strip():
                    c = ShadowCase.from_dict(json.loads(line))
                    if since is None or c.created_at >= since:
                        yield c


def run_shadow(store: Store, plugins: dict[str, EvalPlugin], agent: AgentSpec,
               cases: Iterable[ShadowCase], run_dir: Path, *, campaign_id: str | None = None) -> dict:
    agent = dataclasses.replace(agent, shadow=True)
    wins = ties = losses = 0
    lost: list[str] = []
    statuses: dict[str, int] = {}
    n = 0
    for case in cases:
        plugin = plugins.get(case.plugin)
        if plugin is None:
            statuses["unknown_plugin"] = statuses.get("unknown_plugin", 0) + 1
            continue
        spec = plugin.from_shadow_case({"case_id": case.case_id, **case.payload})
        inst = TaskInstance.canonical(spec)
        t0 = time.time()
        try:
            res = plugin.execute(inst, agent, run_dir=Path(run_dir) / case.case_id, rng_seed=0)
        except Exception as e:  # noqa: BLE001 - harness errors are data, not crashes
            res = RunResult(Status.INFRA_ERROR, None, details={"exception": repr(e)})
        res.wall_time_s = res.wall_time_s or time.time() - t0
        res.instrument = res.instrument or plugin.instrument(inst)
        store.add_result(campaign_id=campaign_id, phase="shadow", agent=agent, instance=inst, result=res,
                         audit={"shadow_case": case.case_id, "incumbent_reward": case.incumbent_reward})
        statuses[res.status.value] = statuses.get(res.status.value, 0) + 1
        n += 1
        if res.reward is None or case.incumbent_reward is None:
            continue
        if res.reward > case.incumbent_reward:
            wins += 1
        elif res.reward < case.incumbent_reward:
            losses += 1
            lost.append(case.case_id)
        else:
            ties += 1
    decided = wins + losses
    p = float(stats.binomtest(wins, decided, 0.5).pvalue) if decided else None
    return {"n_cases": n, "status_counts": statuses, "wins": wins, "ties": ties, "losses": losses,
            "sign_test_p": p, "lost_cases": lost}
