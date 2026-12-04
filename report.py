"""Print results so far, merged over seeds and nodes.
Usage: python report.py [folder globs ...]   (default: results/*)
One table per experiment (folder name without _nodeX). Works on partial results."""
import glob
import json
import os
import re
import sys

import numpy as np

pats = sys.argv[1:] or ["results/*"]
dirs = sorted({d for p in pats for d in glob.glob(p) if os.path.isdir(d)})
exps = {}
for d in dirs:
    exp = re.sub(r"_node\d+$", "", os.path.basename(d.rstrip("/")))
    for f in glob.glob(os.path.join(d, "*", "summary.json")):
        if os.sep + "reliability" + os.sep in f:
            continue
        s = json.load(open(f))
        ff = os.path.join(os.path.dirname(f), "summary_full.json")
        if os.path.exists(ff):                       # full 1,319-question scores from evalfull.py
            full = json.load(open(ff))
            s.update(final_acc=full["full_acc"], base_acc=full["base_full_acc"], n_test=full["n_full"])
        exps.setdefault(exp, {})[s["name"]] = s


def se(x):
    return np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")


for exp, runs in sorted(exps.items()):
    cells = {}
    for s in runs.values():
        cells.setdefault(s["cell"], []).append(s)
    rnd = {s["seed"]: s["final_acc"] for s in cells.get("random", [])}
    n_test = sorted({s["n_test"] for s in runs.values()})
    n_test = n_test[0] if len(n_test) == 1 else f"MIXED {n_test}: run evalfull on all jobs"
    print(f"\n=== {exp}   ({len(runs)} finished jobs, {n_test} test questions)")
    print(f"{'arm':58s} {'seeds':>5s} {'base':>6s} {'final':>6s} {'gain':>7s} {'±SE':>6s} {'vs rand':>8s} {'±SE':>6s}  per-seed gain")
    rows = []
    for cell, ss in cells.items():
        ss = sorted(ss, key=lambda s: s["seed"])
        g = [s["final_acc"] - s["base_acc"] for s in ss]
        d = [s["final_acc"] - rnd[s["seed"]] for s in ss if s["seed"] in rnd]
        rows.append((np.mean([s["final_acc"] for s in ss]), cell, ss, g, d))
    for fin, cell, ss, g, d in sorted(rows, reverse=True):
        per = " ".join(f"s{s['seed']}:{100 * x:+.1f}" for s, x in zip(ss, g))
        vr = f"{100 * np.mean(d):+8.1f} {100 * se(d):6.1f}" if d and cell != "random" else f"{'':8s} {'':6s}"
        print(f"{cell[:58]:58s} {len(ss):5d} {100 * np.mean([s['base_acc'] for s in ss]):6.1f} {100 * fin:6.1f} "
              f"{100 * np.mean(g):+7.1f} {100 * se(g):6.1f} {vr}  {per}")
if not exps:
    print("no finished jobs found in", pats)
print("\n(all numbers in accuracy points; 'vs rand' = mean over seeds of arm minus random on the same seed)")
rels = [f for d in dirs for f in glob.glob(os.path.join(d, "reliability", "summary.json"))]
for f in rels:
    r = json.load(open(f))
    print(f"\n=== reliability ({f})  Spearman between two independent scorings")
    for row in r["rows"]:
        print(f"  {row['score']:13s} candG={row['candG']:3d} probeG={row['probeG']:3d} answers={row['answers_per_rescore']:6d}"
              f"  spearman={row['spearman']:+.3f}  top_overlap={row['top_overlap']:.2f}")
