#!/usr/bin/env python3
"""Test double for the ``harbor`` CLI (no Docker).

Supports ``run -p DIR -a AGENT -o JOBS --job-name NAME [-m MODEL]`` with agents
``oracle`` (runs solution/solve.sh) and ``nop``. The task "container" is a temp
dir: environment files are copied to ./app, RUN lines appended after
``# dyneval-drift`` in the Dockerfile are executed, and absolute paths /app,
/logs, /solution, /tests are rewritten. Writes a Harbor-like job tree with
result.json, verifier/reward.txt and agent/trajectory.json (ATIF-shaped).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def rewrite(text: str, root: Path) -> str:
    for p in ("/app", "/logs", "/solution", "/tests"):
        text = text.replace(p, str(root / p.strip("/")))
    return text


def sh(script: str, root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", "-c", rewrite(script, root)], capture_output=True, text=True, cwd=root / "app")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run")
    r.add_argument("-p", "--path", required=True)
    r.add_argument("-a", "--agent", default="oracle")
    r.add_argument("-o", "--jobs-dir", required=True)
    r.add_argument("--job-name", required=True)
    r.add_argument("-m", "--model")
    r.add_argument("--agent-import-path")
    a, _ = ap.parse_known_args()
    task = Path(a.path)
    root = Path(tempfile.mkdtemp(prefix="fakeharbor_"))
    try:
        (root / "app").mkdir()
        (root / "logs" / "verifier").mkdir(parents=True)
        shutil.copytree(task / "solution", root / "solution")
        shutil.copytree(task / "tests", root / "tests")
        for f in (task / "environment").iterdir():
            if f.name != "Dockerfile":
                shutil.copy(f, root / "app" / f.name)
        df = (task / "environment" / "Dockerfile").read_text()
        if "# dyneval-drift" in df:
            for line in df.split("# dyneval-drift", 1)[1].splitlines():
                if line.strip().startswith("RUN "):
                    sh(line.strip()[4:], root)
        steps = [{"step_id": 1, "source": "user", "message": (task / "instruction.md").read_text()}]
        if a.agent == "oracle":
            out = sh((root / "solution" / "solve.sh").read_text(), root)
            steps.append({"step_id": 2, "source": "agent", "message": "running solution",
                          "tool_calls": [{"tool_call_id": "c1", "function_name": "bash",
                                          "arguments": {"command": "bash /solution/solve.sh"}}],
                          "observation": {"results": [{"source_call_id": "c1",
                                                       "content": (out.stdout + out.stderr)[-2000:]}]},
                          "metrics": {"prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.001}})
        sh((root / "tests" / "test.sh").read_text(), root)
        rf = root / "logs" / "verifier" / "reward.txt"
        reward = float(rf.read_text().strip()) if rf.exists() else None
        trial = Path(a.jobs_dir) / a.job_name / f"{task.name}__trial1"
        (trial / "verifier").mkdir(parents=True, exist_ok=True)
        (trial / "agent").mkdir(exist_ok=True)
        if reward is not None:
            (trial / "verifier" / "reward.txt").write_text(f"{reward}\n")
        (trial / "result.json").write_text(json.dumps({
            "task_name": task.name, "trial_name": trial.name,
            "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "exception_info": None}))
        (trial / "agent" / "trajectory.json").write_text(json.dumps(
            {"schema_version": "ATIF-v1.2", "agent": {"name": a.agent}, "steps": steps}))
        return 0
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
