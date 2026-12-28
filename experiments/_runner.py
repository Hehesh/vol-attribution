"""Shared helpers for the master experiment scripts (the Python counterpart of `source(here("src", ...))`).

Every master script in this folder is a short, ordered list of steps. A step runs one pipeline script from
`scripts/`, which in turn uses the library code in `src/`. Command-line flags are the same for all of them:

    python experiments/<name>.py                  run every step
    python experiments/<name>.py --dry-run        print the commands, run nothing
    python experiments/<name>.py --from-step 3    skip the steps before step 3
    python experiments/<name>.py --only 2         run one step
    python experiments/<name>.py --cluster        write the many-task steps to scripts/slurm/<name>_*.txt
                                                  (one command per line, for scripts/slurm/amend_array.sbatch)
                                                  instead of running them one after another
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Pipeline:
    def __init__(self, name: str, description: str = ""):
        ap = argparse.ArgumentParser(description=description or name)
        ap.add_argument("--dry-run", action="store_true")
        ap.add_argument("--from-step", type=int, default=1)
        ap.add_argument("--only", type=int, default=None)
        ap.add_argument("--cluster", action="store_true")
        self.args = ap.parse_args()
        self.name = name
        self.n = 0

    def _active(self) -> bool:
        return self._selected(self.n)

    def _selected(self, n: int) -> bool:
        a = self.args
        return a.only == n if a.only else n >= a.from_step

    def _run(self, script: str, argv: list) -> None:
        cmd = [sys.executable, f"scripts/{script}", *map(str, argv)]
        print("  $", " ".join(cmd[1:]), flush=True)
        if self.args.dry_run:
            if not (ROOT / "scripts" / script).exists():
                raise FileNotFoundError(script)
            return
        subprocess.run(cmd, cwd=ROOT, check=True)

    def step(self, title: str, script: str, *argv) -> None:
        """One pipeline script, run once."""
        self.n += 1
        if not self._active():
            return
        print(f"\n[{self.name}] step {self.n}: {title}", flush=True)
        self._run(script, list(argv))

    def tasks(self, title: str, commands: list) -> None:
        """Many independent tasks, each a (script, argv) pair: one per origin, replication or arm.

        Run in sequence here; with --cluster they are written out for a job array instead."""
        self.n += 1
        if not self._active():
            return
        if callable(commands):                      # task list that needs the data (e.g. origin counts)
            if self.args.dry_run:
                print(f"\n[{self.name}] step {self.n}: {title} (task list is built from the data when run)")
                return
            commands = commands()
        print(f"\n[{self.name}] step {self.n}: {title} ({len(commands)} tasks)", flush=True)
        if self.args.cluster:
            path = ROOT / "scripts" / "slurm" / f"{self.name}_step{self.n}.txt"
            lines = [f"scripts/{s} " + " ".join(map(str, a)) for s, a in commands]
            print(f"  writing {path.relative_to(ROOT)}; submit with\n  sbatch --array=0-{len(lines) - 1}%40 "
                  f"--export=ALL,MANIFEST={path.relative_to(ROOT)} scripts/slurm/amend_array.sbatch")
            if not self.args.dry_run:
                path.write_text("\n".join(lines) + "\n")
            return
        for script, argv in commands:
            self._run(script, list(argv))
