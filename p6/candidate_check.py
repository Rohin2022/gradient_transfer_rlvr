"""Probe-vs-candidate gradient agreement on a handful of pool questions.

Before a full training run: is the cosine between one candidate's gradient and a large
probe gradient a stable number, or does it change every time the candidate's answers are
re-sampled?

1. Probe. Split the probe into two disjoint halves A and B (probeG answers each) and take
   gT = (gA + gB) / 2. The A-vs-B cosine gives the probe's own reliability
   (Spearman-Brown for the full probe: 2c / (1 + c)).
2. Candidates. Pick n_cand pool questions (by default only ones whose screening answers
   were neither all right nor all wrong, so their gradient is not zero). For every answer
   count G in --cand_Gs, sample `reps` fresh, independent groups of G answers per candidate
   and record cos(g_c, gT), cos(g_c, gA), cos(g_c, gB).
3. Report, per G:
   - per candidate: mean and sd of cos(g_c, gT) across re-samples
   - candidate self-agreement: mean cosine between two re-samples of the same candidate
   - ICC: share of the variance in cos(g_c, gT) that comes from WHICH candidate it is
     rather than WHICH answers were sampled (1 = ranking fully determined, 0 = pure noise)
   - rank agreement of the candidates between two independent re-samples (Spearman)
   - rank agreement when scoring the same candidate gradients against probe half A vs B
     (probe noise only)
   - disattenuated cosine: mean cos / sqrt(candidate self-agreement * probe reliability),
     a rough estimate of the cosine between the noise-free gradients
"""
import argparse
import itertools
import json
import os
import time

import numpy as np
import torch

from . import common as C
from . import data as D
from . import rl
from .gen import get_generator, rl_prompt_ids
from .probe_check import DEFAULTS, cos, ms, spearman


def icc1(M):
    """One-way random-effects ICC(1) for a (candidates x reps) matrix: the reliability of
    a single re-sample. Returns nan when it is undefined."""
    M = np.asarray(M, float)
    n, k = M.shape
    if n < 2 or k < 2:
        return float("nan")
    msb = k * M.mean(1).var(ddof=1)
    msw = M.var(1, ddof=1).mean()
    d = msb + (k - 1) * msw
    return float((msb - msw) / d) if d > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="candidate_check_out")
    ap.add_argument("--model", default=DEFAULTS["model"])
    ap.add_argument("--data", default=DEFAULTS["data"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe_size", type=int, default=1024)
    ap.add_argument("--probeG", type=int, default=16)
    ap.add_argument("--pool_size", type=int, default=256)
    ap.add_argument("--pool_gsm_frac", type=float, default=0.0)
    ap.add_argument("--n_cand", type=int, default=12)
    ap.add_argument("--cand_Gs", default="8,16,32", help="answer counts per candidate group")
    ap.add_argument("--reps", type=int, default=4, help="independent re-samples per candidate and G")
    ap.add_argument("--pick", choices=["learnable", "random"], default="learnable",
                    help="learnable: only candidates whose screening answers were mixed right/wrong")
    ap.add_argument("--screenG", type=int, default=8)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--grad_mode", choices=["lora", "full"], default="lora",
                    help="full = gradients over all base-model weights (as in GradAlign), not the LoRA adapters")
    ap.add_argument("--backend", default=DEFAULTS["backend"])
    ap.add_argument("--max_new", type=int, default=DEFAULTS["max_new"])
    ap.add_argument("--ckpt", default=None, help="optional mid-training ckpt.pt to test at")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    Gs = [int(x) for x in args.cand_Gs.split(",")]
    assert args.reps >= 2 and min(Gs) >= 2

    cfg = dict(DEFAULTS)
    cfg.update(model=args.model, data=args.data, seed=args.seed, pool_size=args.pool_size,
               pool_gsm_frac=args.pool_gsm_frac, probe_size=args.probe_size, probeG=args.probeG,
               depth=args.depth, backend=args.backend, max_new=args.max_new, test_size=0)

    device = C.get_device()
    C.seed_all(args.seed)
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, test = D.rl_sets(cfg)
    for x in probe + pool:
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

    if args.grad_mode == "full":
        assert args.depth is None, "--grad_mode full needs --depth unset"
        C.set_grad_mode("full")
        n_par = sum(p.numel() for p in C.set_grad_depth(model, None))
        print(f"full-parameter gradients: {n_par / 1e6:.1f}M numbers per gradient "
              f"({4 * n_par / 2 ** 30:.2f} GiB in fp32)", flush=True)

    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    n = len(probe)
    print(f"probe {n} questions x {cfg['probeG']} answers, pool {len(pool)}, candidates {args.n_cand}, "
          f"G {Gs} x {args.reps} re-samples, depth {cfg['depth']}, gradients over {args.grad_mode} params", flush=True)

    # ============ 1. probe halves ============
    perm = rng.permutation(n)
    halves = [perm[:n // 2], perm[n // 2:2 * (n // 2)]]
    gAB = []
    for h in halves:
        C.seed_all(args.seed * 1000 + len(gAB) + 1)
        g, _ = rl.probe_gradient(model, gen, [probe[i] for i in h], cfg["probeG"], cfg["depth"],
                                 device, cfg, C.Timer(device))
        gAB.append(g.detach().float().cpu())
    gA, gB = gAB
    gT = (gA + gB) / 2
    cAB = cos(gA, gB)
    rT = 2 * cAB / (1 + cAB) if cAB > 0 else float("nan")
    print(f"\nprobe half A vs half B ({n // 2} questions each): cos = {cAB:+.3f}; "
          f"full-probe reliability (Spearman-Brown) ~ {rT:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)

    # ============ 2. pick candidates ============
    if args.pick == "learnable":
        comps = gen.generate([x["ids"] for x in pool], args.screenG, cfg["max_new"])
        p_screen = np.array([rl.rewards_for(gen, cs, x["answer"]).mean() for x, cs in zip(pool, comps)])
        ok = np.flatnonzero((p_screen > 0) & (p_screen < 1))
        print(f"screening: {len(ok)}/{len(pool)} pool questions had mixed right/wrong answers "
              f"(G={args.screenG})")
        if len(ok) < args.n_cand:
            print("  not enough; filling with random pool questions")
            ok = np.concatenate([ok, rng.permutation(np.setdiff1d(np.arange(len(pool)), ok))])[:args.n_cand]
        cand = rng.choice(ok, size=min(args.n_cand, len(ok)), replace=False)
    else:
        p_screen = None
        cand = rng.choice(len(pool), size=min(args.n_cand, len(pool)), replace=False)
    cand = [int(i) for i in cand]

    # ============ 3. candidate gradients ============
    # One generation call: every candidate gets reps * sum(Gs) independent answers, cut into
    # disjoint groups, so all groups are independent re-samples.
    total = args.reps * sum(Gs)
    C.seed_all(args.seed * 1000 + 99)
    comps = gen.generate([pool[i]["ids"] for i in cand], total, cfg["max_new"])
    params = C.set_grad_depth(model, cfg["depth"])
    rows = []
    selfcos = {G: [] for G in Gs}                        # per candidate: mean pairwise cos between re-samples
    for ci, (q, cs) in enumerate(zip(cand, comps)):
        x, off = pool[q], 0
        for G in Gs:
            gs = []
            for r in range(args.reps):
                grp = cs[off:off + G]; off += G
                rw = rl.rewards_for(gen, grp, x["answer"])
                g = rl.group_grad(model, params, x, grp, rw, device, cfg)
                if g is not None:
                    g = g.detach().float().cpu()
                    gs.append(g)
                rows.append(dict(cand=q, source=x.get("source", ""), G=G, rep=r, p=float(rw.mean()),
                                 zero=g is None,
                                 cosT=cos(g, gT) if g is not None else 0.0,
                                 cosA=cos(g, gA) if g is not None else 0.0,
                                 cosB=cos(g, gB) if g is not None else 0.0,
                                 norm=float(g.norm()) if g is not None else 0.0))
            pc = [cos(a, b) for a, b in itertools.combinations(gs, 2)]
            selfcos[G].append(float(np.mean(pc)) if pc else float("nan"))
        print(f"  candidate {ci + 1}/{len(cand)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    C.set_grad_depth(model, None)

    # ============ 4. report ============
    def mat(G, key):
        M = np.zeros((len(cand), args.reps))
        for r in rows:
            if r["G"] == G:
                M[cand.index(r["cand"]), r["rep"]] = r[key]
        return M

    print(f"\n=== probe vs candidate cosine (probe {n} x {cfg['probeG']}, reliability ~{rT:.2f}) ===")
    summ = {}
    for G in Gs:
        MT, MA, MB, Mp = mat(G, "cosT"), mat(G, "cosA"), mat(G, "cosB"), mat(G, "p")
        zero = float(np.mean([r["zero"] for r in rows if r["G"] == G]))
        print(f"\n--- G = {G} answers per candidate group ({zero:.0%} of groups all right/all wrong -> zero gradient) ---")
        print(f"{'cand':>6s} {'src':>6s} {'p':>5s} {'cos mean':>9s} {'sd':>7s} {'self-cos':>9s}   re-samples")
        for i, q in enumerate(cand):
            print(f"{q:6d} {pool[q].get('source', '')[:6]:>6s} {Mp[i].mean():5.2f} {MT[i].mean():+9.4f} "
                  f"{MT[i].std(ddof=1):7.4f} {selfcos[G][i]:+9.3f}   {np.round(MT[i], 4).tolist()}")
        icc = icc1(MT)
        rr = [spearman(MT[:, a], MT[:, b]) for a, b in itertools.combinations(range(args.reps), 2)]
        rab = [spearman(MA[:, r], MB[:, r]) for r in range(args.reps)]
        sc_mean = ms(selfcos[G])[0]
        mu_cos = float(np.mean(np.abs(MT)))
        dis = mu_cos / np.sqrt(sc_mean * rT) if sc_mean > 0 and rT > 0 else float("nan")
        within, between = float(np.sqrt(MT.var(1, ddof=1).mean())), float(MT.mean(1).std(ddof=1))
        print(f"  sd across re-samples (avg) {within:.4f}  vs  sd of candidate means {between:.4f}")
        print(f"  ICC (share of variance due to the candidate): {icc:+.3f}")
        print(f"  candidate rank agreement, re-sample vs re-sample: Spearman {ms(rr)[0]:+.3f} +/- {ms(rr)[1]:.3f} "
              f"(SE for {len(cand)} items ~{1 / np.sqrt(len(cand) - 1):.2f})")
        print(f"  candidate rank agreement, probe half A vs B (same answers): Spearman {ms(rab)[0]:+.3f}")
        print(f"  candidate self-cos (two re-samples): {sc_mean:+.3f};  mean |cos| with probe {mu_cos:.4f};  "
              f"disattenuated |cos| ~ {dis:.3f}")
        summ[G] = dict(icc=icc, rank_resample=rr, rank_probe_halves=rab, selfcos=selfcos[G], within_sd=within,
                       between_sd=between, mean_abs_cos=mu_cos, disattenuated=dis, zero_frac=zero)

    out = dict(args=vars(args), cand=cand, probe_cos_AB=cAB, probe_reliability=rT,
               p_screen=None if p_screen is None else p_screen.tolist(), rows=rows,
               summary={str(G): v for G, v in summ.items()})
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nwrote {args.out}/results.json  ({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
