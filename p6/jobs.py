"""Split a sweep across nodes, run it with resume, and merge results from many folders.

Job i of the full list runs on node (i % N_NODES). Jobs are ordered seed-major, so
every node finishes seed 0 of its cells before starting seed 1: partial results are
already useful.
"""
import glob
import json
import os
import socket
import traceback

import numpy as np


def expand(cells, seeds):
    return [dict(c, seed=s) for s in seeds for c in cells]


def my_jobs(jobs, node_id, n_nodes):
    return [j for i, j in enumerate(jobs) if i % n_nodes == node_id]


def run_slice(jobs, run_fn, out_dir, node_id=0, n_nodes=1, name_fn=None):
    mine = my_jobs(jobs, node_id, n_nodes)
    print(f"node {node_id}/{n_nodes} on {socket.gethostname()}: {len(mine)} of {len(jobs)} jobs -> {out_dir}")
    for j in mine:
        print("  ", name_fn(j) if name_fn else j)
    os.makedirs(out_dir, exist_ok=True)
    failed = []
    for j in mine:
        try:
            run_fn(j, out_dir)
        except KeyboardInterrupt:
            raise
        except Exception:                              # noqa: BLE001
            tb = traceback.format_exc()
            print(tb)
            failed.append(j)
            with open(os.path.join(out_dir, "FAILED.txt"), "a") as f:
                f.write(json.dumps(j) + "\n" + tb + "\n")
    print(f"node {node_id} finished; {len(failed)} failed" + (" (see FAILED.txt; run the cell again to retry)" if failed else ""))
    return failed


def collect(folders):
    """All summary.json files under the given folders (globs allowed). If the same job
    appears in several folders, the first copy wins."""
    seen, rows = set(), []
    for pat in folders:
        for f in sorted(glob.glob(os.path.join(os.path.expanduser(pat), "**", "summary.json"), recursive=True)):
            if os.sep + "reliability" + os.sep in f:
                continue
            s = json.load(open(f))
            if s.get("name") in seen:
                continue
            seen.add(s.get("name")); s["_dir"] = os.path.dirname(f); rows.append(s)
    return rows


def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def table(rows, baseline="random"):
    """Per cell: mean and SE over seeds of final accuracy and gain, plus the paired
    per-seed difference against the baseline cell (same seed, same test questions)."""
    import pandas as pd
    df = pd.DataFrame(rows)
    if df.empty:
        print("no finished jobs yet"); return df
    base = {r["seed"]: r["final_acc"] for r in rows if r["cell"] == baseline}
    out = []
    for cell, g in df.groupby("cell"):
        d = [r.final_acc - base[r.seed] for r in g.itertuples() if r.seed in base]
        out.append(dict(cell=cell, n_seeds=len(g), final_acc=g.final_acc.mean(), final_se=se(g.final_acc),
                        gain=g.gain.mean(), gain_se=se(g.gain),
                        vs_random=np.mean(d) if d else np.nan, vs_random_se=se(d) if len(d) > 1 else np.nan,
                        seeds=",".join(str(s) for s in sorted(g.seed))))
    t = pd.DataFrame(out).sort_values("final_acc", ascending=False).reset_index(drop=True)
    return t


def mcnemar_pooled(rows, cell, baseline="random"):
    """Per-question paired comparison pooled over seeds: questions the cell gets right and
    the baseline wrong (b) vs the reverse (c). Exact two-sided sign test p-value."""
    from scipy.stats import binomtest
    b = c = 0
    byseed = {r["seed"]: r for r in rows if r["cell"] == baseline}
    for r in rows:
        if r["cell"] != cell or r["seed"] not in byseed:
            continue
        x = json.load(open(os.path.join(r["_dir"], "test_correct.json")))
        y = json.load(open(os.path.join(byseed[r["seed"]]["_dir"], "test_correct.json")))
        b += sum(1 for u, v in zip(x, y) if u and not v); c += sum(1 for u, v in zip(x, y) if v and not u)
    p = binomtest(b, b + c).pvalue if b + c else float("nan")
    return dict(cell=cell, wins=b, losses=c, p_value=p)
