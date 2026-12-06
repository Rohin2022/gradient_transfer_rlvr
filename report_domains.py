"""Text report for the domain sweep (works on partial results).
Usage: python report_domains.py [folder globs ...]     default: results_domains/*
Groups node folders by experiment (mixed, mathonly, ...) and prints, per arm:
  accuracy (mean +- SE over seeds), paired difference vs random and vs equal-compute random,
  compute used, per-domain selection shares, held-out per-domain accuracy change,
  split-half judge (selection differential of each scoring rule), score and probe reliability,
  and selection consistency across rescores."""
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np


def rj(p):
    out = []
    if os.path.exists(p):
        for line in open(p):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


def ms(x):
    x = [v for v in x if v is not None and v == v]
    if not x:
        return "   n/a      "
    m = np.mean(x); se = np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return f"{100 * m:6.1f} ±{100 * se:4.1f}" if se == se else f"{100 * m:6.1f}   n=1"


def main():
    pats = sys.argv[1:] or ["results_domains/*"]
    groups = defaultdict(list)
    for pat in pats:
        for top in sorted(glob.glob(pat)):
            if os.path.isdir(top):
                groups[re.sub(r"_node\d+$", "", os.path.basename(top))].append(top)
    for exp, tops in groups.items():
        jobs = {}
        for top in tops:
            for d in sorted(glob.glob(os.path.join(top, "*", "config.json"))):
                d = os.path.dirname(d)
                name = os.path.basename(d)
                if name in jobs:
                    continue
                jobs[name] = dict(dir=d, cell=name.rsplit("_s", 1)[0], seed=int(name.rsplit("_s", 1)[1]),
                                  summ=json.load(open(os.path.join(d, "summary.json")))
                                  if os.path.exists(os.path.join(d, "summary.json")) else None,
                                  evals=rj(os.path.join(d, "evals.jsonl")), sel=rj(os.path.join(d, "selection.jsonl")),
                                  judge=rj(os.path.join(d, "judge.jsonl")), cfg=json.load(open(os.path.join(d, "config.json"))))
        if not jobs:
            continue
        done = [j for j in jobs.values() if j["summ"]]
        print(f"\n{'=' * 100}\n{exp}: {len(done)} finished of {len(jobs)} started jobs ({', '.join(tops)})")
        cells = sorted({j["cell"] for j in jobs.values()})
        tag = lambda j: j["cfg"].get("tag", "")
        rand = {(tag(j), j["seed"]): j for j in done if j["cfg"]["method"] == "random" and not j["cfg"].get("eqc")}
        eqc = {(tag(j), j["seed"]): j for j in jobs.values() if j["cfg"].get("eqc")}
        screens = [j for j in jobs.values() if j["cfg"]["method"] == "screen"]
        done = [j for j in done if j["cfg"]["method"] != "screen"]
        cells = [c for c in cells if not c.startswith("screen")]

        def eqc_acc(tg, seed, answers):
            e = eqc.get((tg, seed))
            if not e:
                return None
            per = e["cfg"]["batch"] * e["cfg"]["G"]
            step = math.ceil(answers / per)
            hit = [r["gsm8k"] for r in e["evals"] if r["step"] == step]
            return hit[-1] if hit else None

        print("\nGSM8K test accuracy (%; mean ± SE over seeds), paired differences use the same seed")
        print(f"{'arm':52s} {'seeds':>5s} {'final':>12s} {'gain':>12s} {'vs random':>12s} {'vs eq-compute':>13s} "
              f"{'answers':>8s} {'min':>5s}")
        for c in cells:
            js = [j for j in done if j["cell"] == c]
            if not js:
                continue
            fin = [j["summ"]["final_acc"] for j in js]
            gain = [j["summ"]["gain"] for j in js]
            vr = [j["summ"]["final_acc"] - rand[(tag(j), j["seed"])]["summ"]["final_acc"] for j in js
                  if (tag(j), j["seed"]) in rand]
            ve = []
            for j in js:
                a = eqc_acc(tag(j), j["seed"], j["summ"]["planned_answers"])
                if a is not None and not c.startswith("random"):
                    ve.append(j["summ"]["final_acc"] - a)
            ans = np.mean([j["summ"]["compute"]["answers"] for j in js])
            mins = np.mean([j["summ"].get("wall_min", 0) for j in js])
            print(f"{c:52s} {len(js):5d} {ms(fin):>12s} {ms(gain):>12s} {ms(vr):>12s} {ms(ve):>13s} {ans:8.0f} {mins:5.0f}")
        if eqc:
            print("\nEqual-compute random: GSM8K accuracy (%) by training answers (mean over seeds)")
            steps = sorted({r["step"] for e in eqc.values() for r in e["evals"]})
            for s in steps:
                v = [r["gsm8k"] for e in eqc.values() for r in e["evals"] if r["step"] == s]
                ans = [r["cum"]["answers"] for e in eqc.values() for r in e["evals"] if r["step"] == s]
                print(f"  step {s:4d}  answers {np.mean(ans):8.0f}  acc {ms(v)}  (n={len(v)})")

        print("\nHeld-out accuracy change by domain, final - base (points; mean over seeds)")
        doms = sorted({d for j in done for d in j["summ"]["domain_final"]})
        print(f"{'arm':52s} " + " ".join(f"{d:>9s}" for d in doms))
        for c in cells:
            js = [j for j in done if j["cell"] == c]
            if js:
                print(f"{c:52s} " + " ".join(
                    f"{100 * np.mean([j['summ']['domain_final'][d] - j['summ']['domain_base'][d] for j in js]):+9.1f}" for d in doms))

        sj = [j for j in jobs.values() if j["sel"]]
        if screens:
            print("\nNo-training screen (base model): AUC of each score for the needle domain vs the rest / ICC between"
                  " answer halves / needle share of the top 15%")
            for j in sorted(screens, key=lambda j: j["cell"]):
                p_ = os.path.join(j["dir"], "screen.json")
                if os.path.exists(p_):
                    sc = json.load(open(p_))
                    nd = sc.get("needle", "math")
                    g = lambda v, k: v.get(k.replace("needle", "math"), v.get(k))   # older files used *_math keys
                    print(f"  {j['cell']:40s} {nd} {g(sc, 'needle_share'):.2f}  probe split-half cos {sc['probe_half_cos']:+.3f}  " +
                          "  ".join(f"{k} {g(v, 'auc_needle'):.2f}/{v['icc_halves']:+.2f}/{g(v, 'needle_share_top0.15'):.2f}"
                                    for k, v in sc["rules"].items()))
                    for L, row in sc.get("by_G", {}).items():
                        print(f"  {'':40s}   {L:>2s} answers/candidate: AUC/ICC/needle share top 15%  " +
                              "  ".join(f"{k} {v['auc']:.2f}/{v['icc']:+.2f}/{v['needle_share_top15']:.2f}" for k, v in row.items()))
        if sj and any(len(j["sel"][0].get("pool_domain", {})) > 1 for j in sj):
            print("\nShare of the selected prompts by domain: pool share | first rescore -> last rescore")
            for c in cells:
                js = [j for j in sj if j["cell"] == c]
                if js:
                    pool = js[0]["sel"][0]["pool_domain"]
                    f = lambda d, i: np.mean([j["sel"][i]["sel_domain"][d] for j in js])
                    print(f"  {c:52s} " + "  ".join(f"{d} {pool[d]:.2f} | {f(d, 0):.2f} -> {f(d, -1):.2f}" for d in pool))
        if sj:
            print("\nSelection: mean p of selected, overlap with previous selection, Spearman with previous scores")
            for c in cells:
                js = [j for j in sj if j["cell"] == c]
                if js:
                    sp = [r["sel_p_mean"] for j in js for r in j["sel"]]
                    ov = [r["overlap_prev"] for j in js for r in j["sel"] if "overlap_prev" in r]
                    rho = [r["spearman_prev"] for j in js for r in j["sel"] if "spearman_prev" in r]
                    pr = [r["probe_half_cos"] for j in js for r in j["sel"] if "probe_half_cos" in r]
                    print(f"  {c:52s} p {np.mean(sp):.2f}  overlap {np.mean(ov) if ov else float('nan'):.2f}  "
                          f"spearman {np.mean(rho) if rho else float('nan'):+.2f}" +
                          (f"  probe split-half cos {np.mean(pr):+.3f}" if pr else ""))
        jj = [j for j in jobs.values() if j["judge"]]
        if jj:
            rules = ["random", "learn", "cos", "dot", "na", "jk"]
            print("\nSplit-half judge, all grad jobs pooled (selection differential in pool SDs; random = 0, higher is better)")
            for key in ["ind_top0.15", "ind_top0.05", "same_top0.15"]:
                print(f"  {key:12s} " + "  ".join(
                    f"{r} {np.mean([x.get(f'{key}_{r}', np.nan) for j in jj for x in j['judge']]):+.3f}" for r in rules))
            print("  score reliability (Spearman between answer halves, independent probe halves; full-G Spearman-Brown):")
            print("   " + "  ".join(f"{r} {np.nanmean([x.get(f'rel_ind_{r}', np.nan) for j in jj for x in j['judge']]):+.3f}"
                                    f"/{np.nanmean([x.get(f'rel_ind_{r}_fullG', np.nan) for j in jj for x in j['judge']]):+.3f}"
                                    for r in rules[1:]))
            by_p = defaultdict(list)
            for j in jj:
                for x in j["judge"]:
                    by_p[(j["cfg"]["probe_size"], j["cfg"]["probeG"])].append(x)
            print("  by probe size: probe split-half cos | judge top15% (cos, na) with independent halves")
            for (P, pg), xs in sorted(by_p.items()):
                print(f"   probe {P:4d} x {pg:2d}: {np.mean([x['probe_half_cos'] for x in xs]):+.3f} | "
                      f"cos {np.mean([x['ind_top0.15_cos'] for x in xs]):+.3f}  na {np.mean([x['ind_top0.15_na'] for x in xs]):+.3f}")


if __name__ == "__main__":
    main()
