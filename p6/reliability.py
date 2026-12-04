"""How reliable are gradient scores for a given number of answers per candidate (candG)
and per probe prompt (probeG)?

The base model writes 2 x Gmax answers for every pool and probe prompt, once. For each
group size G we form two INDEPENDENT estimates from disjoint answers (half A uses
answers [0:G], half B uses answers [Gmax:Gmax+G]). For every (candG, probeG) pair we
score the pool twice, once from each half, and report how well the two scorings agree:
  spearman : rank correlation between the two scorings
  top_overlap : share of the top `top_frac` set that both scorings pick
The same is reported for learnability p(1-p) (which depends only on candG).
Cost per rescore (answers generated) = pool * candG + probe * probeG.
This job is one block (about 20-40 min on an H100); if it is interrupted it starts over.
"""
import itertools
import json
import os

import numpy as np
import torch

from . import common as C
from . import data as D
from . import rl
from .gen import get_generator, rl_prompt_ids
from .run_rlvr import RL_DEFAULTS


def spearman(a, b):
    from scipy.stats import spearmanr
    r = spearmanr(a, b).correlation
    return float(r) if r == r else 0.0


def top_overlap(a, b, frac):
    k = max(1, int(round(frac * len(a))))
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def run(cfg_over, root, Gs=(4, 8, 16, 32)):
    cfg = dict(RL_DEFAULTS); cfg.update(dict(pool_size=256)); cfg.update(cfg_over)
    out = os.path.join(root, "reliability")
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.json")):
        print("reliability already done"); return json.load(open(os.path.join(out, "summary.json")))
    device = C.get_device()
    C.seed_all(cfg["seed"])
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, _ = D.rl_sets(dict(cfg, test_size=8))
    for x in probe + pool:
        x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
    gen = get_generator(model, tok, device, cfg["backend"], out, cfg["gen_batch"], cfg["vllm_mem"],
                        cfg["max_prompt"] + max(cfg["max_new"], cfg["eval_max_new"]) + 8, cfg["seed"])
    Gmax = max(Gs)
    params = C.set_grad_depth(model, cfg["depth"])
    tm = C.Timer(device)

    # probe: mean gradient per (half, G), accumulated on the GPU
    n = sum(p.numel() for p in params)
    gT = {(h, G): torch.zeros(n, device=device) for h in (0, 1) for G in Gs}
    with tm("gen"):
        pcomps = gen.generate([x["ids"] for x in probe], 2 * Gmax, cfg["max_new"])
    for x, cs in zip(probe, pcomps):
        r_all = rl.rewards_for(gen, cs, x["answer"])
        for h in (0, 1):
            for G in Gs:
                sl = slice(h * Gmax, h * Gmax + G)
                with tm("bwd"):
                    g = rl.group_grad(model, params, x, cs[sl], r_all[sl], device, cfg)
                if g is not None:
                    gT[(h, G)] += g / len(probe)
    print(f"[reliability] probe done (gen {tm.t.get('gen', 0):.0f}s, bwd {tm.t.get('bwd', 0):.0f}s)", flush=True)
    # pool: dot with every probe vector and norms, per (half, candG)
    Q = len(pool)
    dot = {(h, cG, pG): np.zeros(Q) for h in (0, 1) for cG in Gs for pG in Gs}
    nrm = {(h, cG): np.zeros(Q) for h in (0, 1) for cG in Gs}
    p = {(h, cG): np.zeros(Q) for h in (0, 1) for cG in Gs}
    with tm("gen"):
        comps = gen.generate([x["ids"] for x in pool], 2 * Gmax, cfg["max_new"])
    for q, (x, cs) in enumerate(zip(pool, comps)):
        r_all = rl.rewards_for(gen, cs, x["answer"])
        for h in (0, 1):
            for cG in Gs:
                sl = slice(h * Gmax, h * Gmax + cG)
                p[(h, cG)][q] = r_all[sl].mean()
                with tm("bwd"):
                    g = rl.group_grad(model, params, x, cs[sl], r_all[sl], device, cfg)
                if g is None:
                    continue
                nrm[(h, cG)][q] = float(g.norm())
                for pG in Gs:
                    dot[(h, cG, pG)][q] = float(g @ gT[(h, pG)])
        if (q + 1) % 32 == 0:
            print(f"[reliability] pool {q + 1}/{Q}  (gen {tm.t.get('gen', 0):.0f}s, bwd {tm.t.get('bwd', 0):.0f}s)",
                  flush=True)
    rows = []
    for cG, pG in itertools.product(Gs, Gs):
        cos = []
        for h in (0, 1):
            tn = float(gT[(h, pG)].norm())
            cos.append(np.where(nrm[(h, cG)] > 0, dot[(h, cG, pG)] / (nrm[(h, cG)] * tn + 1e-30), 0.0))
        rows.append(dict(score="grad_cos", candG=cG, probeG=pG, answers_per_rescore=Q * cG + len(probe) * pG,
                         spearman=spearman(*cos), top_overlap=top_overlap(*cos, cfg["top_frac"]),
                         spearman_dot=spearman(dot[(0, cG, pG)], dot[(1, cG, pG)])))
    for cG in Gs:
        l0, l1 = p[(0, cG)] * (1 - p[(0, cG)]), p[(1, cG)] * (1 - p[(1, cG)])
        rows.append(dict(score="learnability", candG=cG, probeG=0, answers_per_rescore=Q * cG,
                         spearman=spearman(l0, l1), top_overlap=top_overlap(l0 + 1e-9 * np.random.rand(Q),
                                                                            l1 + 1e-9 * np.random.rand(Q),
                                                                            cfg["top_frac"])))
    np.savez_compressed(os.path.join(out, "raw.npz"),
                        **{f"dot_h{h}_c{c}_p{g}": v for (h, c, g), v in dot.items()},
                        **{f"norm_h{h}_c{c}": v for (h, c), v in nrm.items()},
                        **{f"p_h{h}_c{c}": v for (h, c), v in p.items()},
                        source=np.array([x["source"] for x in pool]))
    summ = dict(rows=rows, pool=Q, probe=len(probe), Gs=list(Gs), depth=cfg["depth"], seconds=tm.t,
                backend=gen.backend)
    C.write_json(os.path.join(out, "summary.json"), summ)
    C.set_grad_depth(model, None)
    return summ
