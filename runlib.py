"""One results layout for every run, so every run is read the same way.

Standard library only: `exp` (the terminal viewer) imports it without torch.

    runs/<name>/
      run.json        manifest: status, pid, phase, progress, command, git SHA, logs
      metrics.jsonl   one line per aggregate measurement (config fields + metric + value)
      items.jsonl     one line per query per evaluation (gold rank, token acc, ...)
      layers.jsonl    one line per edited layer per edit (residuals, weight change, scores)
      logs/*.log

Field names follow notes/research-plan.md, section "Metrics". A row is a flat
dict: the experimental axes (method, round, layers, lambda, batch_size, seed,
config) plus `split`, `metric`, `value`, `n`, `sem`.

Usage in an experiment script:

    run = Run.start(out_dir, kind="mose_paper_check", argv=sys.argv, config=vars(args))
    run.phase("edit", done=3, total=10)
    run.metric(method="mose", config="lam1e4", split="held_new", metric="R@10", value=0.12, n=881)
    run.items(rows)            # list of per-query dicts
    run.finish()               # or it is marked failed on an exception
"""

import atexit
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

REPO: Path = Path(__file__).resolve().parent
RUNS: Path = REPO / "runs"


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def git_provenance(argv: List[str]) -> Dict[str, Any]:
    """Git SHA, dirty-tree fingerprint and the exact command."""
    if os.environ.get("CODE_SHA"):  # code exported with `git archive` (no .git): the queue passes the commit
        return {"git_sha": os.environ["CODE_SHA"], "dirty": False, "dirty_diff_md5": None,
                "code_dir": str(REPO), "command": " ".join([sys.executable] + argv),
                "host": socket.gethostname(), "time": now()}
    sha: str = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True).stdout.strip()
    diff: str = subprocess.run(["git", "diff", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout
    return {
        "git_sha": sha,
        "dirty": bool(diff.strip()),
        "dirty_diff_md5": hashlib.md5(diff.encode()).hexdigest() if diff.strip() else None,
        "command": " ".join([sys.executable] + argv),
        "host": socket.gethostname(),
        "time": now(),
    }


def read_json(path: Path) -> Any:
    f: Any
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json_atomic(path: Path, obj: Any) -> None:
    tmp: Path = path.with_suffix(path.suffix + ".tmp")
    f: Any
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def read_jsonl(path: Path) -> Iterator[Dict[str, Any]]:
    if not path.exists():
        return
    f: Any
    with open(path, "r", encoding="utf-8") as f:
        line: str
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


class Run:
    """Writer side of the layout. One instance per experiment process."""

    def __init__(self, run_dir: Path, manifest: Dict[str, Any]) -> None:
        self.dir: Path = run_dir
        self.manifest: Dict[str, Any] = manifest
        self._finished: bool = False

    @classmethod
    def start(cls, run_dir: Any, kind: str, argv: List[str], config: Dict[str, Any],
              question: str = "", logs: Optional[List[str]] = None) -> "Run":
        """Create or resume `run_dir` and mark it running under this pid."""
        d: Path = Path(run_dir)
        (d / "logs").mkdir(parents=True, exist_ok=True)
        manifest: Dict[str, Any] = {
            "name": d.name,
            "kind": kind,
            "question": question,
            "status": "running",
            "pid": os.getpid(),
            "started": now(),
            "updated": now(),
            "finished": None,
            "phase": "start",
            "progress": None,
            "provenance": git_provenance(argv),
            "config": config,
            "logs": logs or [],
            "headline": None,
        }
        run: Run = cls(d, manifest)
        run._save()
        atexit.register(run._on_exit)
        return run

    def _save(self) -> None:
        self.manifest["updated"] = now()
        write_json_atomic(self.dir / "run.json", self.manifest)

    def _on_exit(self) -> None:
        if not self._finished:
            self.manifest["status"] = "failed"
            self.manifest["finished"] = now()
            self._save()

    def phase(self, name: str, done: Optional[int] = None, total: Optional[int] = None,
              note: str = "") -> None:
        self.manifest["phase"] = name
        self.manifest["progress"] = {"done": done, "total": total, "note": note} if total else (
            {"note": note} if note else None)
        self._save()

    def headline(self, text: str) -> None:
        """One line shown by `exp ls`, e.g. 'best: lam 1e4, held_new R@10 0.031'."""
        self.manifest["headline"] = text
        self._save()

    def _append(self, fname: str, rows: List[Dict[str, Any]]) -> None:
        f: Any
        with open(self.dir / fname, "a", encoding="utf-8") as f:
            r: Dict[str, Any]
            for r in rows:
                f.write(json.dumps(r) + "\n")

    def metric(self, **row: Any) -> None:
        row.setdefault("time", now())
        self._append("metrics.jsonl", [row])

    def metrics(self, base: Dict[str, Any], split: str, agg: Dict[str, Any]) -> None:
        """Write every numeric entry of an evaluate() result as its own row."""
        n: Any = agg.get("n")
        k: str
        v: Any
        for k, v in agg.items():
            if k in ("n",) or k.endswith("_sem") or not isinstance(v, (int, float)):
                continue
            self.metric(**base, split=split, metric=k, value=v, n=n, sem=agg.get(f"{k}_sem"))

    def items(self, rows: List[Dict[str, Any]]) -> None:
        self._append("items.jsonl", rows)

    def layers(self, rows: List[Dict[str, Any]]) -> None:
        self._append("layers.jsonl", rows)

    def finish(self, status: str = "done") -> None:
        self._finished = True
        self.manifest["status"] = status
        self.manifest["finished"] = now()
        self.manifest["phase"] = status
        self._save()
