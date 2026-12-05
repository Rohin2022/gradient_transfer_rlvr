"""Probe-reliability and zero-gradient diagnostics for gradient-based prompt selection.

Part A  Probe reliability. Cosine between probe gradients built from two DISJOINT sets of
        probe questions (several set sizes), plus a re-roll of the same questions.
Part B  Score agreement. Spearman and top-k overlap between pool scores obtained with
        two different probe halves, compared with the same probe re-scored (candidate
        noise only), on all prompts and after excluding zero-gradient prompts.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import common as C
from . import data as D
from . import rl
from .gen import get_generator, rl_prompt_ids

# mirror of RL_DEFAULTS from your job file; edit if yours differ
DEFAULTS = dict(
    model="Qwen/Qwen2.5-0.5B-Instruct", data="real", data_seed=0, seed=0,
    pool_size=256, pool_gsm_frac=0.0, math_max_level=5, probe_size=64, test_size=0,
    max_prompt=512, max_new=400, eval_max_new=512,
    G=8, batch=16, steps=60, lr=5e-5, clip=1.0, micro=16, lora_r=8, lora_alpha=16,
    method="grad", depth=None, R=10, candG=8, probeG=16, probe_ema=0.5, top_frac=0.15,
    score="cos", p_band=(0.2, 0.8),
    backend="auto", gen_batch=512, vllm_mem=0.30, eval_every=0, ckpt_every=5,
)


# ---------------------------------------------------------------- helpers
def rank(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    xs, r, i = x[order], np.empty(len(x)), 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[order[i:j + 1]] = 0.5 * (i + j) + 1          # average rank for ties
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = rank(a), rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra @ ra) * (rb @ rb))
    return float(ra @ rb / d) if d > 0 else float("nan")


def cos(a, b, chunk=1 << 24):
    """Cosine in double precision, in chunks so ~500M-entry full gradients do not need a full double copy."""
    a, b = a.flatten(), b.flatten()
    ab = aa = bb = 0.0
    for i in range(0, a.numel(), chunk):
        x, y = a[i:i + chunk].double(), b[i:i + chunk].double()
        ab += float(x @ y); aa += float(x @ x); bb += float(y @ y)
    return ab / (np.sqrt(aa * bb) + 1e-30)


def agree(a, b, mask, k, rng):
    a, b = np.nan_to_num(a[mask]), np.nan_to_num(b[mask])
    n = len(a)
    if n < 8:
        return dict(n=n, rho=np.nan, se=np.nan, ov=np.nan, chance=np.nan)
    kk = min(k, n)
    ja, jb = 1e-9 * (a.std() + 1e-30), 1e-9 * (b.std() + 1e-30)   # random tie-break
    ta = set(np.argsort(-(a + ja * rng.random(n)))[:kk])
    tb = set(np.argsort(-(b + jb * rng.random(n)))[:kk])
    return dict(n=n, rho=spearman(a, b), se=1 / np.sqrt(n - 1), ov=len(ta & tb), chance=kk * kk / n)


def ms(xs):
    xs = np.array([x for x in xs if np.isfinite(x)], float)
    return (xs.mean(), xs.std()) if len(xs) else (np.nan, np.nan)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="probe_check_out")
    ap.add_argument("--model", default=DEFAULTS["model"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool_size", type=int, default=256)
    ap.add_argument("--pool_gsm_frac", type=float, default=0.0)
    ap.add_argument("--probe_size", type=int, default=64)   # halves of 32 match a 32-question probe
    ap.add_argument("--probeG", type=int, default=16)
    ap.add_argument("--candG", type=int, default=8)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--topk", type=int, default=16)
    ap.add_argument("--backend", default=DEFAULTS["backend"])
    ap.add_argument("--ckpt", default=None, help="optional mid-training ckpt.pt to test at")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cfg = dict(DEFAULTS)
    cfg.update(model=args.model, seed=args.seed, pool_size=args.pool_size, pool_gsm_frac=args.pool_gsm_frac,
               probe_size=args.probe_size, probeG=args.probeG, candG=args.candG, depth=args.depth,
               backend=args.backend, test_size=0)

    device = C.get_device()
    C.seed_all(args.seed)
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, test = D.rl_sets(cfg)
    for x in probe + pool + test:
        x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
    gen = get_generator(model, tok, device, cfg["backend"], args.out, cfg["gen_batch"], cfg["vllm_mem"],
                        max_model_len=cfg["max_prompt"] + max(cfg["max_new"], cfg["eval_max_new"]) + 8,
                        seed=cfg["seed"])
    if args.ckpt:
        opt = torch.optim.AdamW(C.trainable_lora(model), lr=cfg["lr"], weight_decay=0.0)
        st = C.load_ckpt(args.ckpt, model, opt, C.make_scaler(device))
        assert st is not None, f"checkpoint not found: {args.ckpt}"
        gen.weights_changed()
        print("loaded checkpoint at step", st["step"])

    n, Q = len(probe), len(pool)
    print(f"probe questions {n}, pool {Q}, probeG {cfg['probeG']}, candG {cfg['candG']}, depth {cfg['depth']}")
    ncall = [0]

    def probe_grad(idx):
        ncall[0] += 1
        C.seed_all(args.seed * 1000 + ncall[0])
        g, _ = rl.probe_gradient(model, gen, [probe[i] for i in idx], cfg["probeG"], cfg["depth"],
                                 device, cfg, C.Timer(device))
        return g.detach().cpu()

    def score(g):
        ncall[0] += 1
        C.seed_all(args.seed * 1000 + ncall[0])
        sc = rl.score_pool(model, gen, pool, g.to(device), cfg["candG"], cfg["depth"], device, cfg,
                           C.Timer(device), need_grad=True)
        return {a: np.asarray(b) for a, b in sc.items()}

    rng = np.random.default_rng(args.seed)
    t0 = time.time()

    # ============ Part A: probe reliability ============
    half = n // 2
    sizes = sorted({s for s in (max(2, n // 8), max(2, n // 4), half) if 2 * s <= n})
    resA = {m: [] for m in sizes}
    splits = []                                         # (idxA, idxB, gA, gB) at the half-size
    for m in sizes:
        for _ in range(args.reps):
            perm = rng.permutation(n)
            ia, ib = perm[:m], perm[m:2 * m]
            ga, gb = probe_grad(ia), probe_grad(ib)
            resA[m].append(cos(ga, gb))
            if m == half:
                splits.append((ia, ib, ga, gb))
    reroll = [cos(ga, probe_grad(ia)) for ia, _, ga, _ in splits]   # same questions, fresh rollouts

    print("\n=== Part A: cosine between gradients of two DISJOINT probe subsets ===")
    for m in sizes:
        mu, sd = ms(resA[m])
        print(f"  {m:4d} questions x {cfg['probeG']} answers: cos = {mu:+.3f} +/- {sd:.3f}   {np.round(resA[m], 3).tolist()}")
    mu, sd = ms(reroll)
    print(f"  re-roll of the SAME {half} questions:    cos = {mu:+.3f} +/- {sd:.3f}")
    if mu > 0.9999:
        print("  WARNING: re-roll is identical, so sampling is deterministic; seeding is not varying rollouts")
    mbig, rbig = sizes[-1], ms(resA[sizes[-1]])[0]
    if rbig > 0:
        rho1 = rbig / (mbig - rbig * (mbig - 1))        # Spearman-Brown: r_m = m*rho / (1 + (m-1)*rho)
        for rt in (0.5, 0.8):
            need = rt * (1 - rho1) / (rho1 * (1 - rt))
            print(f"  rough projection: ~{need:,.0f} probe questions for reliability {rt} (assumes iid noise per question)")
    else:
        print("  mean cosine <= 0: no usable shared direction at this probe size, so no projection")

    # ============ Part B: score agreement ============
    stats, zero_frac, learn_corr = {}, [], {}
    for s, (ia, ib, ga, gb) in enumerate(splits):
        S1, S2, S3 = score(ga), score(ga), score(gb)    # A, A again (same probe), B
        np.savez_compressed(os.path.join(args.out, f"scores_split{s}.npz"),
                            **{f"{t}_{a}": b for t, S in (("A1", S1), ("A2", S2), ("B", S3)) for a, b in S.items()})
        zero_frac.append([float(np.mean(S["learn"] == 0)) for S in (S1, S2, S3)])
        keys = [k for k in ("cos", "dot") if k in S1]
        for k in keys:
            for comp, (X, Y) in {"probe A vs B": (S1, S3), "same probe, re-scored": (S1, S2)}.items():
                for subset, mask in (("all", np.ones(Q, bool)), ("nonzero", (X["learn"] > 0) & (Y["learn"] > 0))):
                    stats.setdefault(k, {}).setdefault((comp, subset), []).append(agree(X[k], Y[k], mask, args.topk, rng))
            m1 = S1["learn"] > 0
            learn_corr.setdefault(k, []).append(spearman(S1[k][m1], S1["learn"][m1]) if m1.sum() >= 8 else np.nan)

    zf = np.mean(zero_frac, axis=0)
    print(f"\n=== Part B: pool-score agreement (pool {Q}) ===")
    print(f"zero-gradient prompts (all-correct or all-wrong in the candidate rollouts): "
          f"{zf[0]:.0%} / {zf[1]:.0%} / {zf[2]:.0%} per scoring call")
    for k, d in stats.items():
        print(f"\n--- score = {k} ---")
        print(f"{'comparison':25s}{'subset':9s}{'n':>5s}{'spearman':>16s}{'~SE':>7s}   top-{args.topk} overlap (chance)")
        for (comp, subset), L in d.items():
            mu, sd = ms([x["rho"] for x in L])
            print(f"{comp:25s}{subset:9s}{np.mean([x['n'] for x in L]):5.0f}{mu:+9.3f} +/-{sd:5.3f}"
                  f"{np.nanmean([x['se'] for x in L]):7.3f}   {np.nanmean([x['ov'] for x in L]):4.1f} "
                  f"({np.nanmean([x['chance'] for x in L]):.1f})")
        print(f"rank corr of score with learnability p(1-p), nonzero prompts only: {ms(learn_corr[k])[0]:+.3f}")

    out = dict(args=vars(args), sizes=sizes, probe_cos={str(m): v for m, v in resA.items()}, reroll_cos=reroll,
               zero_frac=zero_frac, learn_corr=learn_corr,
               stats={k: {f"{c}|{s}": [{a: float(b) for a, b in x.items()} for x in L] for (c, s), L in d.items()}
                      for k, d in stats.items()})
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}/results.json  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()