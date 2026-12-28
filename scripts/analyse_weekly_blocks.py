"""Apply the earlier block-attribution analyses (H1-H5, curves) to every arm in outputs/weekly/blocks.

First checks that each arm has exactly the origins listed in the cluster manifest; an incomplete arm stops
the run. Writes outputs/weekly/blocks_analysis/<arm>/ and combined tables.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts.analyse_exp import holm
from src.arms import arm_tag, daily_path

BASE = ROOT / "outputs/weekly"


def manifest_arms(manifest: Path) -> dict:
    """arm tag -> (expected origins, model, variance) from the block lines of the manifest."""
    expected, info = Counter(), {}
    for line in manifest.read_text().splitlines():
        if not line.startswith("scripts/run_exp.py"):
            continue
        tokens = shlex.split(line)
        get = lambda key, default="": tokens[tokens.index(key) + 1] if key in tokens else default
        tag = arm_tag(get("--horizon", "daily"), get("--variance", "session"), get("--sample"), get("--info"), get("--model"))
        if "--window-len" in tokens:
            tag += f"_w{get('--window-len')}"
        expected[tag] += 1
        info[tag] = (get("--model"), get("--variance", "session"))
    return {tag: (n, *info[tag]) for tag, n in expected.items()}


def run(script, *arguments):
    env = {**os.environ, "OMP_NUM_THREADS": "1"}
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / script), *map(str, arguments)], cwd=ROOT, env=env,
                          capture_output=True, text=True)
    if done.returncode:
        raise RuntimeError(f"{script} {arguments} failed:\n{done.stderr[-3000:]}")
    return done.stdout


def holm_table(primary, h4):
    """The ten primary tests of docs/PREREG.md (H1, H2, H4 over both models), Holm-adjusted within each arm pair."""
    first = primary[primary.hyp.isin(["H1", "H2"])][["hyp", "model", "contrast", "est", "lo", "hi", "p", "arm"]]
    fourth = h4.assign(hyp="H4", contrast="beta similarity, " + h4.method).rename(
        columns={"beta": "est", "beta_lo": "lo", "beta_hi": "hi"})[["hyp", "model", "contrast", "est", "lo", "hi", "p", "arm"]]
    table = pd.concat([first, fourth], ignore_index=True)
    table["stem"] = [re.sub(r"_(HAR|XGBoost)(?=(_w\d+)?$)", "", a) for a in table.arm]
    table["p_holm"] = float("nan")
    for stem, group in table.groupby("stem"):
        if len(group) != 10:
            raise ValueError(f"{stem}: expected ten primary tests, found {len(group)}")
        table.loc[group.index, "p_holm"] = holm(group.p.to_numpy())
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--manifest", type=Path, default=ROOT / "scripts/slurm/manifest.txt")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    blocks, out = args.base / "blocks", args.base / "blocks_analysis"
    arms = manifest_arms(args.manifest)
    short = {tag: (len(list((blocks / tag).glob("origin_*.npz"))), n) for tag, (n, *_) in arms.items()}
    incomplete = {tag: v for tag, v in short.items() if v[0] != v[1]}
    if incomplete:
        raise SystemExit(f"Incomplete arms (found, expected): {incomplete}")
    print(f"{len(arms)} arms complete, {sum(v[0] for v in short.values())} origin files")

    def analyse(item):
        tag, (_, model, variance) = item
        common = ("--tag", tag, "--model", model, "--dir", blocks, "--out", out)
        run("analyse_exp.py", *common)
        run("analyse_h4.py", *common, "--data", daily_path(variance))
        run("analyse_h5.py", *common, "--data", daily_path(variance))
        return tag

    with ThreadPoolExecutor(args.workers) as pool:
        for tag in pool.map(analyse, arms.items()):
            print("analysed", tag, flush=True)

    # Curve summaries pair the two models of one arm; the script writes fixed file names, so rename after each pair.
    stems = sorted({re.sub(r"_(HAR|XGBoost)(?=(_w\d+)?$)", "", tag) for tag in arms})
    for stem in stems:
        head, window = (stem[: stem.rindex("_w")], stem[stem.rindex("_w"):]) if re.search(r"_w\d+$", stem) else (stem, "")
        pair = [f"{head}_{m}{window}:{m}" for m in ("HAR", "XGBoost")]
        run("analyse_curves.py", "--root", out, "--tags", *pair)
        for name in ("curves_summary", "curves_profile"):
            shutil.move(out / f"{name}.csv", out / f"{stem}_{name}.csv")

    combined = {"primary": [], "h4": [], "h5": [], "criteria": []}
    for tag, (_, model, _) in arms.items():
        for name in ("primary", "h4", "h5"):
            combined[name].append(pd.read_csv(out / tag / f"{name}.csv").assign(arm=tag))
        fid = pd.read_csv(out / tag / "fidelity.csv")
        rel = pd.read_csv(out / tag / "reliability.csv")
        for method in ("LOO", "Shapley", "Banzhaf", "Datamodel", "SizeMatched"):
            f = fid[(fid.method == method) & (fid.window == 0) & (fid.values_window == 0)].groupby("kind").rho.mean()
            t = fid[(fid.method == method) & (fid.window >= 1) & (fid.values_window == 0)].groupby("kind").rho.mean()
            r = rel[(rel.method == method) & (rel.window == 0) & (rel.budget_perms == rel.budget_perms.max())].reliability
            combined["criteria"].append(pd.DataFrame([{"arm": tag, "model": model, "method": method,
                                                       "fidelity_random": f.get("rand"), "fidelity_contiguous": f.get("contig"),
                                                       "reliability": r.mean() if len(r) else None,
                                                       "transfer_random": t.get("rand"), "transfer_contiguous": t.get("contig")}]))
    for name, parts in combined.items():
        pd.concat(parts).to_csv(out / f"all_{name}.csv", index=False)
    holm_table(pd.concat(combined["primary"]), pd.concat(combined["h4"])).to_csv(out / "all_primary_holm.csv", index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
