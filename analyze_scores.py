"""Assess the selection scores of finished (or running) RLVR jobs. CPU only, no training.
Usage: python analyze_scores.py [folder globs ...] [--out DIR] [--no-sketch]
       (default folders: results/rlvr*;  default out: analysis/)

Reads what run_rlvr.py saves in each job folder: summary.json, test_correct.json, selection.jsonl,
scores_step*.npz (scores, p, dot, cos, norm, CountSketch of each candidate gradient) and probe_step*.pt.

A  paired test vs random: per-question wins/losses pooled over seeds (exact sign test), and how
   concentrated training was (distinct prompts trained, share of steps on the top 10% of prompts).
B  ranking stability across rescores within a job: overlap / Jaccard / Spearman with the previous
   rescore and overlap with the first one (chance overlap = k/Q), mean p of the selected prompts.
C  score reliability: agreement between seeds at the same rescore step (same pool and probe,
   independent rollouts and LoRA init), and how much the gradient score is just learnability p(1-p).
D  probe drift and staleness: cosine between probe gradients of different rescores (raw and EMA),
   and, from the saved sketches, how much the candidate ranking changes when only the probe is
   swapped for the one from another rescore (probe drift alone) vs the logged change (probe drift +
   candidate drift + rollout noise). A sketch check compares sketched dots with the logged exact dots.
Writes analysis/scores_report.txt, analysis/scores_analysis.json and a few PNGs."""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, spearmanr


def sp(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def topk(x, k):
    return set(np.argsort(-np.asarray(x, float), kind="stable")[:k].tolist())


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return float(np.mean(xs)) if xs else float("nan")


def se(xs):
    xs = [x for x in xs if x is not None and x == x]
    return float(np.std(xs, ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else float("nan")


def f(x, w=6, p=3):
    return f"{x:{w}.{p}f}" if x is not None and x == x else f"{'-':>{w}s}"


class CountSketch:
    """Same sketch as p6.rl.CountSketch (seed 12345), rebuilt on the CPU."""
    def __init__(self, n, dim, seed=12345):
        import torch
        gen = torch.Generator().manual_seed(seed)
        self.dim = dim
        self.bucket = torch.randint(0, dim, (n,), generator=gen)
        self.sign = torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1

    def __call__(self, g):
        import torch
        out = torch.zeros(self.dim, dtype=torch.float32)
        return out.index_add_(0, self.bucket, g.flatten().float() * self.sign).numpy()


def load_jobs(pats):
    jobs = []
    for pat in pats:
        for d in sorted(glob.glob(os.path.join(pat, "*", "config.json"))):
            d = os.path.dirname(d)
            if os.path.basename(d) == "reliability":
                continue
            cfg = json.load(open(os.path.join(d, "config.json")))
            exp = re.sub(r"_node\d+$", "", os.path.basename(os.path.dirname(d)))
            name = os.path.basename(d)
            j = dict(dir=d, exp=exp, name=name, cell=name.rsplit("_s", 1)[0], seed=cfg.get("seed", 0), cfg=cfg)
            sf = os.path.join(d, "summary.json")
            j["summary"] = json.load(open(sf)) if os.path.exists(sf) else None
            steps = sorted(int(re.search(r"step(\d+)", p).group(1)) for p in glob.glob(os.path.join(d, "scores_step*.npz")))
            j["score_steps"] = steps
            j["probe_steps"] = sorted(int(re.search(r"step(\d+)", p).group(1))
                                      for p in glob.glob(os.path.join(d, "probe_step*.pt")))
            sj = os.path.join(d, "selection.jsonl")
            j["selection"] = [json.loads(l) for l in open(sj)] if os.path.exists(sj) else []
            jobs.append(j)
    return jobs


def sig(z):
    """Nonzero where the prompt carries a training signal (gradient norm, or p(1-p) for learnability arms)."""
    n = z.get("norm")
    return n if n is not None and np.any(n > 0) else z["learn"]


def npz(j, step, keys=("score", "p", "dot", "cos", "norm", "learn", "selected")):
    z = np.load(os.path.join(j["dir"], f"scores_step{step}.npz"))
    out = {k: z[k] for k in keys if k in z.files}
    if "score" not in out:          # runs from before commit 6ef82ae saved only the raw scores
        c = j["cfg"]
        out["score"] = out["learn"] if c.get("method") in ("learn", "learn_random") else out[c.get("score", "cos")]
        Q = len(out["p"]); k = max(c.get("batch", 16), int(round(c.get("top_frac", 0.15) * Q)))
        out["selected"] = np.argsort(-out["score"], kind="stable")[:k]
    return out


def main():
    args = sys.argv[1:]
    out_dir, use_sketch = "analysis", True
    if "--out" in args:
        i = args.index("--out"); out_dir = args[i + 1]; args = args[:i] + args[i + 2:]
    if "--no-sketch" in args:
        use_sketch = False; args.remove("--no-sketch")
    pats = args or ["results/rlvr*"]
    os.makedirs(out_dir, exist_ok=True)
    jobs = load_jobs(pats)
    lines = []

    def P(s=""):
        print(s, flush=True); lines.append(s)

    if not jobs:
        P(f"no job folders (with config.json) under {pats}"); return
    res = dict(paired={}, stability={}, reliability={}, drift={})
    by_exp = defaultdict(lambda: defaultdict(list))
    for j in jobs:
        by_exp[j["exp"]][j["cell"]].append(j)

    for exp, cells in sorted(by_exp.items()):
        P(f"\n######## {exp}   ({sum(len(v) for v in cells.values())} jobs: "
          + ", ".join(f"{c} x{len(v)}" for c, v in sorted(cells.items())) + ")")

        # ---------------- A: paired per-question test vs random ----------------
        P("\n=== A. paired test vs random (per-question, pooled over seeds) and training concentration")
        rnd = {j["seed"]: j for j in cells.get("random", []) if j["summary"]}
        P(f"{'arm':52s} {'seeds':>5s} {'final':>6s} {'vs rand':>8s} {'wins':>5s} {'losses':>6s} {'p':>7s} "
          f"{'distinct':>8s} {'top10%':>6s}")
        for cell, js in sorted(cells.items()):
            done = [j for j in js if j["summary"]]
            if not done:
                P(f"{cell[:52]:52s}  (no finished seeds)"); continue
            w = l = 0; diffs = []
            for j in done:
                if cell == "random" or j["seed"] not in rnd:
                    continue
                x = json.load(open(os.path.join(j["dir"], "test_correct.json")))
                y = json.load(open(os.path.join(rnd[j["seed"]]["dir"], "test_correct.json")))
                w += sum(1 for u, v in zip(x, y) if u and not v); l += sum(1 for u, v in zip(x, y) if v and not u)
                diffs.append(j["summary"]["final_acc"] - rnd[j["seed"]]["summary"]["final_acc"])
            pv = binomtest(w, w + l).pvalue if w + l else float("nan")
            tc = [np.asarray(j["summary"].get("train_counts", []), float) for j in done]
            tc = [t for t in tc if t.sum() > 0]
            distinct = mean([float((t > 0).sum()) for t in tc])
            top10 = mean([float(np.sort(t)[::-1][:max(1, len(t) // 10)].sum() / t.sum()) for t in tc])
            fin = mean([j["summary"]["final_acc"] for j in done])
            vr = f"{100 * mean(diffs):+8.1f}" if diffs else f"{'':8s}"
            P(f"{cell[:52]:52s} {len(done):5d} {100 * fin:6.1f} {vr} {w if diffs else '':>5} {l if diffs else '':>6} "
              f"{f(pv, 7, 4) if diffs else '':>7s} {f(distinct, 8, 0)} {f(top10, 6, 2)}")
            res["paired"][f"{exp}/{cell}"] = dict(n=len(done), final=fin, vs_random=mean(diffs), wins=w, losses=l,
                                                 p=pv, distinct_trained=distinct, top10_share=top10)
        P("(vs rand in accuracy points; wins = test questions arm right & random wrong, same seed; "
          "top10% = share of training draws on the 10% most-used prompts; uniform = 0.10)")

        # ---------------- B: stability across rescores ----------------
        P("\n=== B. ranking stability across rescores (mean over seeds; chance overlap = k/Q)")
        for cell, js in sorted(cells.items()):
            js = [j for j in js if j["selection"]]
            if not js:
                continue
            Q = len(np.load(os.path.join(js[0]["dir"], f"scores_step{js[0]['score_steps'][0]}.npz"))["p"]) \
                if js[0]["score_steps"] else None
            k = js[0]["selection"][0]["k"]
            P(f"\n{cell}   k={k}, Q={Q}, chance overlap={k / Q:.3f}" if Q else f"\n{cell}   k={k}")
            P(f"{'step':>5s} {'seeds':>5s} {'ovl_prev':>8s} {'jacc_prev':>9s} {'spear_prev':>10s} {'ovl_first':>9s} "
              f"{'probe_cos_raw':>13s} {'probe_cos_ema':>13s} {'probe_rew':>9s} {'sel_p':>6s}")
            steps = sorted({r["step"] for j in js for r in j["selection"]})
            rows = []
            for st in steps:
                rs = [r for j in js for r in j["selection"] if r["step"] == st]
                row = dict(step=st, n=len(rs), **{key: mean([r.get(key) for r in rs]) for key in
                           ("overlap_prev", "jaccard_prev", "spearman_prev", "overlap_first",
                            "probe_cos_prev_raw", "probe_cos_prev_ema", "probe_reward")})
                row["sel_p"] = mean([float(np.mean(r["selected_p"])) for r in rs if r.get("selected_p")])
                rows.append(row)
                P(f"{st:5d} {len(rs):5d} {f(row['overlap_prev'], 8)} {f(row['jaccard_prev'], 9)} "
                  f"{f(row['spearman_prev'], 10)} {f(row['overlap_first'], 9)} {f(row['probe_cos_prev_raw'], 13)} "
                  f"{f(row['probe_cos_prev_ema'], 13)} {f(row['probe_reward'], 9)} {f(row['sel_p'], 6)}")
            res["stability"][f"{exp}/{cell}"] = dict(k=k, Q=Q, rows=rows)

        # ---------------- C: reliability across seeds + learnability ----------------
        P("\n=== C. score reliability: agreement between seeds at the same rescore step")
        P("(same pool and probe; independent rollouts and LoRA init. At step 0 all seeds compute the same function"
          " (LoRA B=0) but differ in rollouts and in the LoRA A init that the B-gradients depend on. Overlap is of the top-k; chance = k/Q)")
        P(f"{'arm':44s} {'step':>5s} {'pairs':>5s} {'spear_score':>11s} {'spear_p':>7s} {'topk_ovl':>8s} "
          f"{'spear_nz':>8s} {'zero_sig':>8s} | within job: {'sp(score,p(1-p))':>16s} {'ovl(score,learn)':>16s}")
        for cell, js in sorted(cells.items()):
            js = [j for j in js if j["score_steps"]]
            if not js:
                continue
            rel_rows = []
            for st in sorted(set.intersection(*[set(j["score_steps"]) for j in js]) if len(js) > 1
                             else js[0]["score_steps"]):
                Z = [npz(j, st) for j in js]
                k = len(Z[0]["selected"]); Q = len(Z[0]["p"])
                pairs = [(a, b) for a in range(len(Z)) for b in range(a + 1, len(Z))]
                spear = [sp(Z[a]["score"], Z[b]["score"]) for a, b in pairs]
                spear_p = [sp(Z[a]["p"], Z[b]["p"]) for a, b in pairs]
                ovl = [len(topk(Z[a]["score"], k) & topk(Z[b]["score"], k)) / k for a, b in pairs]
                spear_nz = []
                for a, b in pairs:
                    nz = (sig(Z[a]) > 0) & (sig(Z[b]) > 0)
                    spear_nz.append(sp(Z[a]["score"][nz], Z[b]["score"][nz]))
                zero = mean([float(np.mean(z["learn"] == 0)) for z in Z])
                sl = mean([sp(z["score"], z["learn"]) for z in Z])
                ol = mean([len(topk(z["score"], k) & topk(z["learn"] + 1e-9 * np.random.rand(Q), k)) / k for z in Z])
                row = dict(step=st, pairs=len(pairs), spearman=mean(spear), spearman_se=se(spear),
                           spearman_p=mean(spear_p), topk_overlap=mean(ovl), chance=k / Q,
                           spearman_nonzero=mean(spear_nz), zero_signal=zero, spear_score_learn=sl, ovl_score_learn=ol)
                rel_rows.append(row)
                P(f"{cell[:44]:44s} {st:5d} {len(pairs):5d} {f(row['spearman'], 11)} {f(row['spearman_p'], 7)} "
                  f"{f(row['topk_overlap'], 8)} {f(row['spearman_nonzero'], 8)} {f(zero, 8)} | "
                  f"{'':12s}{f(sl, 16)} {f(ol, 16)}")
            res["reliability"][f"{exp}/{cell}"] = rel_rows
        P("(spear_nz = only prompts with a nonzero gradient in both seeds; sp(score,p(1-p)) near 1 means the"
          " gradient score mostly re-ranks by learnability)")

        # ---------------- D: probe drift + staleness ----------------
        P("\n=== D. probe drift and score staleness")
        for cell, js in sorted(cells.items()):
            js = [j for j in js if j["probe_steps"]]
            if not js:
                continue
            import torch
            P(f"\n{cell}")
            per_seed = []
            for j in js:
                steps = j["probe_steps"]
                pr = {s: torch.load(os.path.join(j["dir"], f"probe_step{s}.pt"), map_location="cpu") for s in steps}
                raw = np.array([[float(torch.nn.functional.cosine_similarity(pr[a]["gT_new"].float().flatten(),
                                                                            pr[b]["gT_new"].float().flatten(), dim=0))
                                 for b in steps] for a in steps])
                ema = np.array([[float(torch.nn.functional.cosine_similarity(pr[a]["gT"].float().flatten(),
                                                                            pr[b]["gT"].float().flatten(), dim=0))
                                 for b in steps] for a in steps])
                d = dict(seed=j["seed"], steps=steps, probe_cos_raw=raw.tolist(), probe_cos_ema=ema.tolist())
                if use_sketch:
                    sk_steps = [s for s in steps if s in j["score_steps"]
                                and "sketch" in np.load(os.path.join(j["dir"], f"scores_step{s}.npz")).files]
                    if sk_steps:
                        dim = np.load(os.path.join(j["dir"], f"scores_step{sk_steps[0]}.npz"))["sketch"].shape[1]
                        cs = CountSketch(pr[steps[0]]["gT_new"].numel(), dim)
                        skP = {s: cs(pr[s]["gT"]) for s in steps}          # the (EMA) probe each rescore used
                        fid, stale = [], {}
                        for t in sk_steps:
                            z = np.load(os.path.join(j["dir"], f"scores_step{t}.npz"))
                            S = z["sketch"].astype(np.float32); nz = z["norm"] > 0
                            own = S @ skP[t]
                            fid.append(sp(own[nz], z["dot"][nz]))
                            for t2 in steps:                                # same candidates, probe from step t2
                                if t2 != t:
                                    other = S @ skP[t2]
                                    stale[(t, t2)] = sp(own[nz], other[nz])
                        d.update(sketch_fidelity=dict(zip(sk_steps, fid)),
                                 probe_swap_spearman={f"{a}->{b}": v for (a, b), v in stale.items()})
                per_seed.append(d)
            # print mean over seeds
            steps = per_seed[0]["steps"]
            same = [d for d in per_seed if d["steps"] == steps]
            raw = np.mean([d["probe_cos_raw"] for d in same], 0); ema = np.mean([d["probe_cos_ema"] for d in same], 0)
            P(f"  cosine between probe gradients of rescores (mean over {len(same)} seeds). rows/cols = steps {steps}")
            P("  raw (this rescore's probe only):")
            for s, r in zip(steps, raw):
                P(f"   {s:4d} " + " ".join(f(x, 6) for x in r))
            P("  EMA (the probe actually used for scoring):")
            for s, r in zip(steps, ema):
                P(f"   {s:4d} " + " ".join(f(x, 6) for x in r))
            if use_sketch and any("probe_swap_spearman" in d for d in per_seed):
                fid = [v for d in per_seed for v in d.get("sketch_fidelity", {}).values()]
                P(f"  sketch check: Spearman(sketched dot, exact dot) = {mean(fid):.3f} (min {min(fid):.3f}); "
                  "near 1 means the sketch results below are trustworthy")
                lag = defaultdict(list)
                for d in per_seed:
                    for key, v in d.get("probe_swap_spearman", {}).items():
                        a, b = map(int, key.split("->"))
                        lag[b - a].append(v)
                P("  probe-swap staleness: Spearman(candidates scored with own probe, same candidates scored with the"
                  " probe from lag steps later/earlier), nonzero-gradient prompts")
                for L in sorted(lag):
                    P(f"   lag {L:+4d}: {mean(lag[L]):.3f} ± {f(se(lag[L]), 5)}  (n={len(lag[L])})")
                cons = res["stability"].get(f"{exp}/{cell}", {}).get("rows", [])
                P(f"  compare: logged Spearman with previous rescore (probe + candidate drift + noise) = "
                  f"{mean([r['spearman_prev'] for r in cons]):.3f}")
            res["drift"][f"{exp}/{cell}"] = per_seed

        # ---------------- figures ----------------
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            stab = {c: v for c, v in res["stability"].items() if c.startswith(exp + "/")}
            if stab:
                fig, ax = plt.subplots(1, 3, figsize=(14, 4))
                for c, v in stab.items():
                    st = [r["step"] for r in v["rows"]]
                    lab = c.split("/", 1)[1]
                    ax[0].plot(st, [r["overlap_prev"] for r in v["rows"]], "o-", label=lab)
                    ax[1].plot(st, [r["spearman_prev"] for r in v["rows"]], "o-", label=lab)
                    rel = res["reliability"].get(c, [])
                    ax[2].plot([r["step"] for r in rel], [r["spearman"] for r in rel], "o-", label=lab)
                    if v["Q"]:
                        ax[0].axhline(v["k"] / v["Q"], color="gray", ls=":", lw=1)
                ax[0].set_title("top-k overlap with previous rescore"); ax[1].set_title("Spearman with previous rescore")
                ax[2].set_title("Spearman between seeds, same step")
                for a in ax:
                    a.set_xlabel("training step"); a.grid(alpha=0.3)
                ax[0].legend(fontsize=7)
                fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{exp}_stability.png"), dpi=150); plt.close(fig)
            for c, per_seed in res["drift"].items():
                if not c.startswith(exp + "/"):
                    continue
                steps = per_seed[0]["steps"]
                same = [d for d in per_seed if d["steps"] == steps]
                fig, ax = plt.subplots(1, 2, figsize=(10, 4))
                for a, key, t in ((ax[0], "probe_cos_raw", "raw probe"), (ax[1], "probe_cos_ema", "EMA probe")):
                    m = np.mean([d[key] for d in same], 0)
                    im = a.imshow(m, vmin=0, vmax=1, cmap="viridis")
                    a.set_xticks(range(len(steps))); a.set_xticklabels(steps)
                    a.set_yticks(range(len(steps))); a.set_yticklabels(steps)
                    for i in range(len(steps)):
                        for jj in range(len(steps)):
                            a.text(jj, i, f"{m[i, jj]:.2f}", ha="center", va="center", color="w", fontsize=8)
                    a.set_title(f"cosine between {t} gradients"); a.set_xlabel("step"); a.set_ylabel("step")
                fig.colorbar(im, ax=ax)
                fn = re.sub(r"[^A-Za-z0-9_.-]", "_", c)
                fig.savefig(os.path.join(out_dir, f"{fn}_probe_drift.png"), dpi=150); plt.close(fig)
        except Exception as e:                                  # noqa: BLE001
            P(f"(figures skipped: {e})")

    open(os.path.join(out_dir, "scores_report.txt"), "w").write("\n".join(lines) + "\n")
    json.dump(res, open(os.path.join(out_dir, "scores_analysis.json"), "w"), indent=1, default=float)
    print(f"\nwrote {out_dir}/scores_report.txt, scores_analysis.json and PNGs")


if __name__ == "__main__":
    main()
