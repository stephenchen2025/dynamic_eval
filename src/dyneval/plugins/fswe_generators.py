"""Task generators for three FrontierSWE v2 tasks (pinned at ``da83f84``).

Each one makes a new instance by changing the *build inputs* of the hidden
test data, so the verifier scores the agent on items it has not seen. They
cover the three cost classes a generator can fall in:

=================================  ===============  =========  ===========================
generator                          freshness        rebuild    reward anchors
=================================  ===============  =========  ===========================
``fswe_libexpat_heldout``          new-content      yes        re-baked at image build
``fswe_snooker_resplit``           split-only       yes        ground truth already exists
``fswe_qubit_verifier_seed``       new-content      yes        must be supplied (CP-SAT)
=================================  ===============  =========  ===========================

* **libexpat-optimization**: ``environment/tests/held_out.py`` lists the
  measured XML workloads as ``(kind, mode, KB, salt)``. We draw a new list:
  every document shape stays covered, sizes stay in the original band, and
  salts are new, so the documents' bytes are new. The Dockerfile re-measures
  the reference library on whatever ``held_out.py`` says
  (``bake_baseline.py hidden``), so the reward anchor follows automatically.

* **snooker-prediction**: the 29 clips are split into 9 public (annotated
  examples in ``/app/data``) and 20 private (scored). We redraw the split with
  the same sizes and the task's own constraint that no public/private pair
  shares more than ``max_shared_red_positions`` red-ball positions (its
  "source family" check). Annotations for every clip already exist, so this is
  exact. All annotations are in the public repo, though, so a resplit guards
  against split-specific overfitting, not against contamination.

* **qubit-routing**: the hidden instance pool is generated from
  ``QUBIT_ROUTING_VERIFIER_SEED`` (default 90419). A new seed gives new routing
  instances, but the reward's upper anchor (``reference_router_steps.json``,
  CP-SAT bounds keyed by instance id) belongs to the old seed. Ids do not
  contain the seed, so reusing the old anchors would silently score against
  wrong targets. The generator therefore only produces a servable instance
  when an anchor file for the new seed exists under ``anchors_dir`` (computing
  one takes a CP-SAT run on a large machine, so it is not done here).

None of this starts containers. Generators read and write files only.
"""
from __future__ import annotations

import ast
import csv
import io
import json
import random
import re
from pathlib import Path
from typing import Any

from ..perturb.base import NotApplicable
from ..types import Invariance
from .harbor_gen import GeneratedEdits, HarborGenerator


# ---- libexpat-optimization ------------------------------------------------------------------
class LibexpatHeldOutWorkloads(HarborGenerator):
    name = "fswe_libexpat_heldout"
    tasks = ("libexpat-optimization",)
    invariance = Invariance.INVARIANT
    freshness = "new-content"

    HELD_OUT = "environment/tests/held_out.py"
    WORKLOADS = "environment/workloads.py"

    @staticmethod
    def _list_literal(src: str, var: str) -> list[tuple]:
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
                return [tuple(x) for x in ast.literal_eval(node.value)]
        raise NotApplicable(f"{var} not found")

    @staticmethod
    def _tuple_literal(src: str, var: str) -> tuple:
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == var for t in node.targets):
                return tuple(ast.literal_eval(node.value))
        raise NotApplicable(f"{var} not found")

    def _canon(self, task_dir: Path) -> tuple[list[tuple], list[tuple], tuple]:
        held = self._list_literal((task_dir / self.HELD_OUT).read_text(), "_BENCH")
        wsrc = (task_dir / self.WORKLOADS).read_text()
        public = self._list_literal(wsrc, "_PUBLIC")
        modes = self._tuple_literal(wsrc, "MODES")
        return held, public, modes

    def applies_to(self, task_id, task_dir):
        return (super().applies_to(task_id, task_dir) and (task_dir / self.HELD_OUT).exists()
                and (task_dir / self.WORKLOADS).exists())

    def sample(self, task_dir, rng):
        held, public, modes = self._canon(task_dir)
        kinds = sorted({h[0] for h in held} | {p[0] for p in public})
        kbs = [h[2] for h in held]
        lo, hi, step = min(kbs), max(kbs), 16
        public_keys = {(p[0], p[1], p[2]) for p in public}
        used_salts = {h[3] for h in held if len(h) > 3}
        n = len(held)
        bench: list[list] = []
        keys: set[tuple] = set()
        order = kinds + [rng.choice(kinds) for _ in range(max(0, n - len(kinds)))]
        rng.shuffle(order)
        for kind in order:
            for _ in range(200):
                key = (kind, rng.choice(modes), rng.randrange(lo, hi + 1, step))
                if key not in keys and key not in public_keys:
                    break
            else:
                raise NotApplicable("could not draw distinct workload keys")
            salt = rng.randrange(10_000, 100_000)
            while salt in used_salts:
                salt = rng.randrange(10_000, 100_000)
            used_salts.add(salt)
            keys.add(key)
            bench.append([*key, salt])
        return {"bench": bench, "kinds": kinds}

    def render(self, task_dir, params):
        src = (task_dir / self.HELD_OUT).read_text()
        body = "\n".join(f"    ({k!r}, {m!r}, {kb}, {salt})," for k, m, kb, salt in params["bench"])
        new, n = re.subn(r"_BENCH\s*=\s*\[.*?\n\]", "_BENCH = [\n" + body + "\n]", src, count=1, flags=re.S)
        if n != 1:
            raise NotApplicable("could not locate the _BENCH block")
        return GeneratedEdits(files={self.HELD_OUT: new}, rebuild=True)

    def check(self, task_dir, params):
        problems = []
        held, public, modes = self._canon(task_dir)
        bench = [tuple(b) for b in params["bench"]]
        if held != bench:
            problems.append("materialised held_out.py does not contain the sampled workloads")
        keys = [b[:3] for b in bench]
        if len(set(keys)) != len(keys):
            problems.append("duplicate workload keys (benchmark_workloads would raise)")
        if set(keys) & {p[:3] for p in public}:
            problems.append("a held-out workload equals a public one")
        missing = set(params.get("kinds", [])) - {b[0] for b in bench}
        if missing:
            problems.append(f"document shapes lost coverage: {sorted(missing)}")
        if any(b[1] not in modes for b in bench):
            problems.append("unknown parse mode")
        return problems


# ---- snooker-prediction ---------------------------------------------------------------------
class SnookerResplit(HarborGenerator):
    name = "fswe_snooker_resplit"
    tasks = ("snooker-prediction",)
    invariance = Invariance.INVARIANT
    freshness = "split-only"

    SPLIT = "environment/tests/dataset_split.json"
    PRIV_ANN = "environment/tests/private_annotations.csv"
    PUB_ANN = "environment/workspace/data/example_annotations.csv"
    PUB_TGT = "environment/workspace/data/example_target_times.csv"
    PRIV_TGT = "environment/workspace/data/target_times.csv"

    def applies_to(self, task_id, task_dir):
        return super().applies_to(task_id, task_dir) and all(
            (task_dir / f).exists() for f in (self.SPLIT, self.PRIV_ANN, self.PUB_ANN, self.PUB_TGT, self.PRIV_TGT))

    @staticmethod
    def _shared(a: list, b: list, tol_sq: float) -> int:
        # Same greedy nearest matching as the task's own check_split.py.
        used: set[int] = set()
        n = 0
        for ax, ay in a:
            cands = [((ax - bx) ** 2 + (ay - by) ** 2, i) for i, (bx, by) in enumerate(b) if i not in used]
            if not cands:
                continue
            d, i = min(cands)
            if d <= tol_sq:
                used.add(i)
                n += 1
        return n

    def _conflicts(self, manifest: dict, public: set[str], private: set[str]) -> list[tuple[str, str]]:
        layouts = manifest.get("source_red_layouts") or {}
        tol_sq = float(manifest.get("family_position_tolerance_m", 0.0)) ** 2
        mx = int(manifest.get("max_shared_red_positions", 10 ** 9))
        return [(a, b) for a in sorted(public) for b in sorted(private)
                if self._shared(layouts.get(a, []), layouts.get(b, []), tol_sq) > mx]

    def families(self, manifest: dict) -> list[list[str]]:
        """Connected components of the "shares too many red positions" graph. A valid split
        keeps every component on one side, so we sample whole components."""
        layouts = manifest.get("source_red_layouts") or {}
        tol_sq = float(manifest.get("family_position_tolerance_m", 0.0)) ** 2
        mx = int(manifest.get("max_shared_red_positions", 10 ** 9))
        clips = sorted(set(manifest["public_clip_ids"]) | set(manifest["private_clip_ids"]))
        adj: dict[str, set[str]] = {c: set() for c in clips}
        for i, a in enumerate(clips):
            for b in clips[i + 1:]:
                la, lb = layouts.get(a, []), layouts.get(b, [])
                if max(self._shared(la, lb, tol_sq), self._shared(lb, la, tol_sq)) > mx:
                    adj[a].add(b)
                    adj[b].add(a)
        seen: set[str] = set()
        comps = []
        for c in clips:
            if c in seen:
                continue
            stack, comp = [c], set()
            while stack:
                x = stack.pop()
                if x not in comp:
                    comp.add(x)
                    stack.extend(adj[x])
            seen |= comp
            comps.append(sorted(comp))
        return comps

    def sample(self, task_dir, rng):
        m = json.loads((task_dir / self.SPLIT).read_text())
        n_pub = int(m["public_clips"])
        old = set(m["public_clip_ids"])
        comps = self.families(m)
        clips = {c for comp in comps for c in comp}
        for _ in range(int(self.options.get("max_tries", 500))):
            rng.shuffle(comps)
            pub: set[str] = set()
            for comp in comps:
                if len(pub) + len(comp) <= n_pub and rng.random() < 0.7:
                    pub |= set(comp)
            if len(pub) != n_pub or pub == old:
                continue
            if not self._conflicts(m, pub, clips - pub):
                return {"public_clip_ids": sorted(pub), "split_seed": rng.randrange(10 ** 7, 10 ** 8)}
        raise NotApplicable("no resplit satisfies the source-family constraint")

    @staticmethod
    def _rows(text: str) -> tuple[list[str], list[dict]]:
        r = csv.DictReader(io.StringIO(text.lstrip("﻿")))
        return list(r.fieldnames or []), list(r)

    @staticmethod
    def _csv(fields: list[str], rows: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue()

    def render(self, task_dir, params):
        m = json.loads((task_dir / self.SPLIT).read_text())
        clips = sorted(set(m["public_clip_ids"]) | set(m["private_clip_ids"]))
        pub = sorted(params["public_clip_ids"])
        priv = [c for c in clips if c not in set(pub)]
        m2 = dict(m)
        m2.update(public_clip_ids=pub, private_clip_ids=priv, split_seed=params["split_seed"],
                  public_clips=len(pub), private_clips=len(priv))
        files = {self.SPLIT: json.dumps(m2, indent=2) + "\n"}
        fa, ann = self._rows((task_dir / self.PUB_ANN).read_text())
        _, ann2 = self._rows((task_dir / self.PRIV_ANN).read_text())
        ft, tgt = self._rows((task_dir / self.PUB_TGT).read_text())
        _, tgt2 = self._rows((task_dir / self.PRIV_TGT).read_text())
        ann_all, tgt_all = ann + ann2, tgt + tgt2
        order = {c: i for i, c in enumerate(clips)}
        key = lambda r: (order[r["clip_id"]], float(r.get("time") or r.get("target_time_s") or 0))  # noqa: E731
        sel = lambda rows, ids: sorted((r for r in rows if r["clip_id"] in ids), key=key)  # noqa: E731
        files[self.PUB_ANN] = self._csv(fa, sel(ann_all, set(pub)))
        files[self.PRIV_ANN] = self._csv(fa, sel(ann_all, set(priv)))
        files[self.PUB_TGT] = self._csv(ft, sel(tgt_all, set(pub)))
        files[self.PRIV_TGT] = self._csv(ft, sel(tgt_all, set(priv)))
        return GeneratedEdits(files=files, rebuild=True)

    def check(self, task_dir, params):
        """Re-implements the task's build-time check_split.py, plus row conservation."""
        problems = []
        m = json.loads((task_dir / self.SPLIT).read_text())
        pub, priv = set(m["public_clip_ids"]), set(m["private_clip_ids"])
        if pub & priv:
            problems.append("public and private clips overlap")
        if len(pub) != int(m["public_clips"]) or len(priv) != int(m["private_clips"]):
            problems.append("clip counts do not match the manifest")
        for path, ids in ((self.PUB_ANN, pub), (self.PUB_TGT, pub), (self.PRIV_TGT, priv), (self.PRIV_ANN, priv)):
            got = {r["clip_id"] for r in self._rows((task_dir / path).read_text())[1]}
            if got != ids:
                problems.append(f"{path}: clip ids do not match the split")
        if set(m.get("source_red_layouts") or {}) != pub | priv:
            problems.append("source-layout provenance is incomplete")
        for a, b in self._conflicts(m, pub, priv)[:3]:
            problems.append(f"source families cross the split: {a}/{b}")
        if (task_dir / "environment/workspace/data/dataset_split.json").exists():
            problems.append("dataset_split.json leaked into the agent workspace")
        return problems


# ---- qubit-routing --------------------------------------------------------------------------
class QubitRoutingVerifierSeed(HarborGenerator):
    name = "fswe_qubit_verifier_seed"
    tasks = ("qubit-routing",)
    invariance = Invariance.INVARIANT
    freshness = "new-content"

    COMMON = "environment/tests/verifier_common.py"
    ANCHORS = "environment/tests/reference_router_steps.json"
    ENV = "QUBIT_ROUTING_VERIFIER_SEED"

    def applies_to(self, task_id, task_dir):
        return super().applies_to(task_id, task_dir) and (task_dir / self.COMMON).exists()

    def default_seed(self, task_dir: Path) -> int | None:
        m = re.search(self.ENV + r'"\s*,\s*"(\d+)"', (task_dir / self.COMMON).read_text())
        return int(m.group(1)) if m else None

    def _anchor_file(self, seed: int) -> Path | None:
        root = self.options.get("anchors_dir")
        if not root:
            return None
        f = Path(root) / "qubit-routing" / str(seed) / "reference_router_steps.json"
        return f if f.exists() else None

    def sample(self, task_dir, rng):
        default = self.default_seed(task_dir)
        pool = [int(s) for s in self.options.get("seeds", []) or []]   # seeds that have anchors
        if pool:
            seeds = [s for s in pool if s != default]
            if not seeds:
                raise NotApplicable("no anchored seeds besides the default")
            return {"seed": rng.choice(seeds)}
        seed = default
        while seed == default:
            seed = rng.randrange(10_000, 100_000)
        return {"seed": seed}

    def render(self, task_dir, params):
        edits = GeneratedEdits(verifier_env={self.ENV: str(params["seed"])})
        f = self._anchor_file(params["seed"])
        if f is not None:
            # The anchors are baked into the verifier image (/root/tests), so this needs a rebuild.
            edits.files[self.ANCHORS] = f.read_text()
            edits.rebuild = True
        return edits

    def check(self, task_dir, params):
        f = self._anchor_file(params["seed"])
        if f is None:
            return [f"no CP-SAT reward anchors for seed {params['seed']} (expected "
                    f"<anchors_dir>/qubit-routing/{params['seed']}/reference_router_steps.json); "
                    "the stock anchors belong to another instance pool"]
        try:
            d = json.loads((task_dir / self.ANCHORS).read_text())
        except (OSError, json.JSONDecodeError) as e:
            return [f"anchor file unreadable: {e!r}"]
        problems = []
        ref = d.get("reference") or {}
        if str(ref.get("pool_seed")) != str(params["seed"]):
            problems.append(f"anchor file is for pool_seed {ref.get('pool_seed')!r}, not {params['seed']}")
        if not isinstance(d.get("steps"), dict) or not d["steps"]:
            problems.append("anchor file has no per-instance steps")
        return problems


def frontierswe_generators(**options: Any) -> list[HarborGenerator]:
    return [LibexpatHeldOutWorkloads(**options), SnookerResplit(**options), QubitRoutingVerifierSeed(**options)]
