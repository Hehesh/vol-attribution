"""Side-by-side summary of the regime-game results across variants (reads outputs/des)."""
import sys
from pathlib import Path
import pandas as pd
d = Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/des")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
rows = []
for model in ("HAR", "XGBoost"):
    for label, fn in [("all test days", f"effects_{model}.csv"), ("in-range days only", f"effects_{model}_in-range.csv"),
                      ("excluding 2020", f"effects_{model}_excluding_2020.csv")]:
        t = pd.read_csv(d / fn)
        fam = t[t.important_familywise]; cel = t[t.important_cellwise]
        rows.append({"model": model, "variant": label, "cells": len(t), "cellwise_flags": len(cel), "familywise_flags": len(fam),
                     "familywise_cells": "; ".join(f"{r.arm} / {r.test_stratum}" for r in fam.itertuples())})
print(pd.DataFrame(rows).to_string(index=False))
print()
for model in ("HAR", "XGBoost"):
    for suf in ("", "_cuts5-50-95", "_cuts33-67", "_cuts10-30-70-90"):
        t = pd.read_csv(d / f"effects_{model}{suf}.csv")
        top = t[(t.arm.str.startswith("remove above")) & (t.test_stratum == t.arm.str.replace("remove ", "", regex=False))]
        a = pd.read_csv(d / f"attribution_{model}{suf}.csv")
        r = top.iloc[0]
        print(f"{model:8s} cuts{suf or '_default':18s} remove-top-band effect on top stratum {r.effect:8.4f}  null q95 {r.null_q95:8.4f}  cell {bool(r.important_cellwise)!s:5}  family {bool(r.important_familywise)!s:5}  "
              f"fidelity LOO/Sh/Bz {a.set_index('method').fidelity_spearman.round(2).to_dict()}")
