"""Arms of the domain sweep ('mixed' = 5-domain pool, 'mathonly' = MATH-only pool), with
answer budgets, the equal-compute random arm, and a cost model for splitting jobs across nodes.

Tier 1 (core):   random | learn p(1-p) | grad cos, probe M | grad cos, probe L | grad noise-aware (eb), probe L
                 | random_eqc: random trained until it has generated as many answers as the most
                   expensive selection arm, evaluated at each arm's matched budget
Tier 2 (knobs):  grad cos, probe S | grad eb, probe M | grad dot, probe L | grad cos, probe L x 4 answers
                 (same probe answers as M x 16: more questions, fewer answers each)
Tier 3 (extra):  top 5% versions of grad cos L and grad eb L
Full: probes S/M/L = 32/128/512 questions x 16 answers, pool 512, 60 steps, rescore every 10 steps.
"""
import math

from .run_mixed import planned_answers, job_name, MIX_DEFAULTS


def settings(mode):
    if mode == "full":
        base = dict(steps=60, pool_size=512, max_new=400, eval_max_new=512, eval_every=15, domain_eval_size=150,
                    test_size=0, R=10)
        P = dict(S=32, M=128, L=512)
    elif mode == "fast":
        base = dict(steps=20, pool_size=128, max_new=256, eval_max_new=320, eval_every=10, domain_eval_size=40,
                    test_size=300, R=5)
        P = dict(S=16, M=64, L=128)
    else:                                              # smoke: tiny random model on the CPU
        base = dict(steps=6, pool_size=30, max_new=24, eval_max_new=16, eval_every=3, domain_eval_size=6,
                    test_size=12, R=3, model="tiny-random", data="synthetic", backend="hf", smoke_reward=True,
                    batch=4, G=4, micro=8, gen_batch=64, sketch_dim=64)
        P = dict(S=4, M=8, L=16)
    return base, P


def arms(mode="full", tiers=(1, 2), setup="mixed"):
    base, P = settings(mode)
    base = dict(base, setup=setup)
    g = dict(base, method="grad", depth=None, candG=8, probeG=16, probe_ema=0.5, top_frac=0.15, score="cos")
    t = {1: [dict(base, method="random"),
             dict(base, method="learn", candG=8, top_frac=0.15),
             dict(g, probe_size=P["M"]),
             dict(g, probe_size=P["L"]),
             dict(g, probe_size=P["L"], noise_aware="eb")],
         2: [dict(g, probe_size=P["S"]),
             dict(g, probe_size=P["M"], noise_aware="eb"),
             dict(g, probe_size=P["L"], score="dot"),
             dict(g, probe_size=P["L"], probeG=4)],
         3: [dict(g, probe_size=P["L"], top_frac=0.05),
             dict(g, probe_size=P["L"], top_frac=0.05, noise_aware="eb")]}
    cells = [c for k in sorted(tiers) for c in t[k]]
    for c in cells:                                    # the probe used by non-grad arms only matters for data building
        c.setdefault("probe_size", P["L"])
    # equal-compute random arm
    full = lambda c: dict(MIX_DEFAULTS, **c)
    per_step = full(cells[0])["batch"] * full(cells[0])["G"]
    budgets = {job_name(dict(full(c), seed=0)).rsplit("_s", 1)[0]: planned_answers(full(c)) for c in cells}
    sel = {k: v for k, v in budgets.items() if not k.startswith("random")}
    if 1 in tiers and sel:
        steps = math.ceil(max(sel.values()) / per_step)
        match = sorted({math.ceil(v / per_step) for v in sel.values()} | {full(cells[0])["steps"]})
        eqc = dict(base, method="random", eqc=True, steps=steps, eval_at=match, eval_every=0,
                   save_every=max(10, steps // 20), probe_size=P["L"])
        cells.append(eqc)
        budgets[job_name(dict(full(eqc), seed=0)).rsplit("_s", 1)[0]] = planned_answers(full(eqc))
    return cells, budgets


def est_cost(cfg):
    """Rough relative cost (answer-equivalents) for load balancing: generated answers, plus
    backward work for gradient scoring, plus greedy evaluations, plus start-up."""
    c = dict(MIX_DEFAULTS, **cfg)
    if c["method"] == "screen":
        return 1.25 * (c["pool_size"] * c["candG"] + c["probe_size"] * c["probeG"]) + 3000
    a = planned_answers(c)
    if c["method"] == "grad":
        a += 0.25 * math.ceil(c["steps"] / c["R"]) * (c["pool_size"] * c["candG"] + c["probe_size"] * c["probeG"])
    n_ev = len(c.get("eval_at") or []) + (c["steps"] // c["eval_every"] if c["eval_every"] else 0) + 1
    return a + n_ev * 0.5 * ((c["test_size"] or 1319) + 5 * c["domain_eval_size"]) + 3000


def gradalign_tag(over):
    """Short job-name suffix for the GradAlign-style knobs (empty when all are at their defaults)."""
    t = ""
    if over.get("corrupt"):
        t += f"_corrupt{over['corrupt']:g}"
    if over.get("temperature", 1.0) != 1.0 or over.get("top_p", 1.0) != 1.0:
        t += f"_T{over.get('temperature', 1.0):g}p{over.get('top_p', 1.0):g}"
    if over.get("loss_agg", "sum") != "sum":
        t += f"_{over['loss_agg']}"
    if over.get("max_new"):
        t += f"_len{over['max_new']}"
    if over.get("model"):
        t += "_" + over["model"].split("/")[-1].replace("Qwen2.5-", "q").replace("-Instruct", "i")
    if over.get("top_frac"):
        t += f"_top{over['top_frac']:g}"
    return t


def mathfrac_arms(mode="full", fracs=(0.0, 0.1, 0.25, 0.5, 1.0), distractors=("arc",), eqc=False, na=False,
                  screen=True, needle="math", screen_only=False, screen_candG=16, candG=8, probe_size=None, over=None):
    """Needle-share dose-response (needle = MATH by default, or GSM8K train items outside the probe for
    the in-task regime, or Countdown with a Countdown probe and test: GradAlign's scenario 2). The pool is
    the needle (share f) + distractor domains (the rest, split equally); the probe is GSM8K (Countdown for
    needle countdown). `over` sets GradAlign-style knobs for every arm (corrupt, temperature, top_p,
    loss_agg, max_new, model, top_frac) and adds them to the job names. Per share: a no-training screen (seed 0 only; AUC of each score for
    MATH vs distractor, split-half ICC), then random, learnability and gradient cosine (probe L) at the
    same steps; --na adds the noise-aware arm, --eqc the equal-compute random arm."""
    base, P = settings(mode)
    cells, budgets = [], {}
    full = lambda c: dict(MIX_DEFAULTS, **c)
    for f in fracs:
        mix = {needle: f} if f > 0 else {}
        for d in distractors:
            if 1 - f > 0:
                mix[d] = mix.get(d, 0) + (1 - f) / len(distractors)
        pre = {"math": "m", "gsm8k": "g", "countdown": "c"}[needle]
        ov = dict(over or {})
        tag = (f"{pre}{f:g}-{'+'.join(distractors)}" if f < 1 else f"{pre}1") + gradalign_tag(ov)
        b = dict(base, setup="mixed", mix=mix, tag=tag, probe_size=probe_size or P["L"], needle=needle,
                 target="countdown" if needle == "countdown" else "gsm8k")
        top = ov.pop("top_frac", None) or 0.15
        b.update(ov)
        g = dict(b, method="grad", depth=None, candG=candG, probeG=16, probe_ema=0.5, top_frac=top, score="cos")
        cs = [dict(b, method="random"), dict(b, method="learn", candG=candG, top_frac=top), g]
        if na:
            cs.append(dict(g, noise_aware="eb"))
        if eqc:
            per = full(b)["batch"] * full(b)["G"]
            sel = [planned_answers(full(c)) for c in cs if c["method"] != "random"]
            cs.append(dict(b, method="random", eqc=True, steps=math.ceil(max(sel) / per),
                           eval_at=sorted({math.ceil(v / per) for v in sel} | {full(b)["steps"]}), eval_every=0,
                           save_every=max(10, math.ceil(max(sel) / per) // 20)))
        if screen_only:
            cs = []
        if screen or screen_only:
            cs.insert(0, dict(b, method="screen", candG=screen_candG, probeG=16, screen_only_seed0=True))
        for c in cs:
            if c["method"] != "screen":
                budgets[job_name(dict(full(c), seed=0)).rsplit("_s", 1)[0]] = planned_answers(full(c))
        cells += cs
    return cells, budgets
