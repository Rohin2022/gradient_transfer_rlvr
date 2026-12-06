"""RLVR pieces for mixed-domain pools: per-item rewards, per-answer gradients (for the
noise-aware score and the split-half judge), probe halves, pool scoring, one training step
and per-domain evaluation, all with compute counters.

Per-answer gradients. For a group of G answers we need s_i = grad log pi(y_i | q) for each
answer (not only their weighted sum). LoRA matrices are small, so the per-answer gradient of
a LoRA weight W (out x in) is sum_t g_t x_t^T, where x_t is the layer input and g_t the
gradient at its output for that answer's row. Forward hooks keep x, tensor hooks on the
output receive g, and one batched backward gives all per-answer gradients. The first
groups of each run are checked against the ordinary summed gradient; if they disagree the
code falls back to one backward per answer (slower, same numbers).
"""
import time

import numpy as np
import torch

from .common import autocast, amp_dtype, flat_grad, zero_grad, set_grad_depth, GRAD_SCALE
from . import domains as DOM
from .rl import loo_advantages, seq_logprobs


# ---------------------------------------------------------------- compute counters
CATS = ("train", "score_cand", "score_probe", "eval")


def new_compute():
    return {c: dict(answers=0, gen_tokens=0, prompt_tokens=0, bwd_seqs=0, bwd_tokens=0, gen_s=0.0, bwd_s=0.0)
            for c in CATS}


def add(comp, cat, **kw):
    for k, v in kw.items():
        comp[cat][k] = comp[cat].get(k, 0) + v


def totals(comp, n_params=None):
    """Training + selection totals (evaluation excluded). flops_est: 2N per generated or prompt
    token for sampling, 4N per token for a LoRA forward+backward (frozen base: no weight grads)."""
    t = {k: sum(comp[c][k] for c in ("train", "score_cand", "score_probe")) for k in comp["train"]}
    t["select_answers"] = comp["score_cand"]["answers"] + comp["score_probe"]["answers"]
    t["select_gen_tokens"] = comp["score_cand"]["gen_tokens"] + comp["score_probe"]["gen_tokens"]
    if n_params:
        t["flops_est"] = 2 * n_params * (t["gen_tokens"] + t["prompt_tokens"]) + 4 * n_params * t["bwd_tokens"]
    return t


def _gen_counts(prompts, comps, G):
    return dict(answers=len(prompts) * G, gen_tokens=int(sum(len(c) for cs in comps for c in cs)),
                prompt_tokens=int(sum(len(p) * G for p in prompts)))


# ---------------------------------------------------------------- rewards
def rewards_item(gen, comps, item, smoke=False):
    """0/1 reward per answer. Items marked "corrupt" (noisy-reward pools, as in GradAlign's
    scenario 1) get coin-flip rewards that ignore the answer: Bernoulli(0.5) from the global
    numpy RNG (part of the checkpoint), so their expected policy gradient is exactly zero."""
    if item.get("corrupt"):
        return (np.random.random(len(comps)) < 0.5).astype(float)
    if smoke:                                         # tiny random model: deterministic pseudo-reward
        return np.array([float(sum(c) % 3 == 0) for c in comps])
    return np.array([DOM.check(gen.decode(c), item) for c in comps])


def answer_logprobs(model, item, comps, device, cfg):
    """log pi(answer) per answer: the token sum (loss_agg 'sum', default) or the per-token mean
    (loss_agg 'tok': each answer divided by its own length, which is roughly what GradAlign's
    token-mean loss over mini-batches of similar-length answers does)."""
    lp = seq_logprobs(model, item["ids"], comps, device)
    if cfg.get("loss_agg", "sum") == "tok":
        lp = lp / torch.tensor([max(1, len(c)) for c in comps], device=lp.device, dtype=lp.dtype)
    return lp


# ---------------------------------------------------------------- per-answer gradients
class PerSampleGrads:
    """Context manager: during forward/backward of a batch of rows, collects each row's
    gradient for every LoRA weight in `params`. After backward, .flat(B) -> (B, n) tensor in
    the same order as common.flat_grad(params) (not divided by GRAD_SCALE)."""

    def __init__(self, model, params):
        self.params = params
        want = {id(p) for p in params}
        self.mods = []
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and (".lora_A." in name + "." or ".lora_B." in name + ".") \
                    and id(mod.weight) in want:
                self.mods.append(mod)
        self.acc, self.handles = {}, []
        self.dt = None

    def _hook(self, mod, inp, out):
        if not out.requires_grad:
            return
        x = inp[0].detach()
        wid = id(mod.weight)

        def bh(g):
            B = g.shape[0]
            gg = g.reshape(B, -1, g.shape[-1]).float()
            xx = x.reshape(B, -1, x.shape[-1]).float()
            ps = torch.bmm(gg.transpose(1, 2), xx)          # (B, out, in)
            self.acc[wid] = self.acc[wid] + ps if wid in self.acc else ps
        out.register_hook(bh)

    def __enter__(self):
        self.acc = {}
        self.handles = [m.register_forward_hook(self._hook) for m in self.mods]
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []

    def flat(self, B, device):
        cols = []
        for p in self.params:
            v = self.acc.get(id(p))
            cols.append(v.reshape(B, -1) if v is not None else torch.zeros(B, p.numel(), device=device))
        self.acc = {}
        return torch.cat(cols, 1)


class GroupGrad:
    """Gradient of one group of answers, optionally with per-answer score-function gradients."""

    def __init__(self, model, params, device, cfg):
        self.model, self.params, self.device, self.cfg = model, params, device, cfg
        self.ps = PerSampleGrads(model, params) if params else None
        self.checked, self.mode = 0, "hooks"

    def __call__(self, item, comps, r, per_answer=False):
        """Returns (g_hat (n,) or None, S (G, n) per-answer grads or None, n_bwd_seqs, n_bwd_tokens)."""
        cfg, device = self.cfg, self.device
        adv = loo_advantages(r)
        G = len(comps)
        nz = [i for i in range(G) if adv[i] != 0]
        if not nz:
            return None, None, 0, 0
        ntok = int(sum(len(item["ids"]) + len(comps[i]) for i in nz))
        while True:
            zero_grad(self.params)
            try:
                S = self._run(item, comps, adv, nz, per_answer)
                break
            except torch.cuda.OutOfMemoryError:
                zero_grad(self.params); torch.cuda.empty_cache()
                if cfg["micro"] == 1:
                    raise
                cfg["micro"] = max(1, cfg["micro"] // 2)
                print(f"[oom] backward: micro -> {cfg['micro']}", flush=True)
        g = flat_grad(self.params)
        zero_grad(self.params)
        if S is not None and self.checked < 3 and self.mode == "hooks":
            w = torch.tensor([adv[i] / G for i in range(G)], device=S.device, dtype=S.dtype)
            rec = (w[:, None] * S).sum(0)
            rel = float((rec - g).norm() / (g.norm() + 1e-30))
            self.checked += 1
            if rel > 2e-2:
                print(f"[per-answer] hook gradients disagree with the summed gradient (rel err {rel:.3g}); "
                      f"switching to one backward per answer", flush=True)
                self.mode = "loop"
                S = self._loop(item, comps, nz)
            elif self.checked == 1:
                print(f"[per-answer] hook gradients match the summed gradient (rel err {rel:.2e})", flush=True)
        return g, S, len(nz), ntok

    def _run(self, item, comps, adv, nz, per_answer):
        cfg, device = self.cfg, self.device
        G = len(comps)
        if per_answer and self.mode == "loop":
            S = self._loop(item, comps, nz)
            zero_grad(self.params)
            for s in range(0, len(nz), cfg["micro"]):            # still need the summed gradient in .grad
                sub = nz[s:s + cfg["micro"]]
                lp = answer_logprobs(self.model, item, [comps[i] for i in sub], device, cfg)
                a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
                (GRAD_SCALE * (a * lp).sum() / G).backward()
            return S
        S = torch.zeros(G, sum(p.numel() for p in self.params), device=device) if per_answer else None
        for s in range(0, len(nz), cfg["micro"]):
            sub = nz[s:s + cfg["micro"]]
            if per_answer:
                with self.ps:
                    lp = answer_logprobs(self.model, item, [comps[i] for i in sub], device, cfg)
                    a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
                    (GRAD_SCALE * (a * lp).sum() / G).backward()
                rows = self.ps.flat(len(sub), device)               # = GRAD_SCALE * a_i / G * s_i
                scale = torch.tensor([float(GRAD_SCALE * adv[i] / G) for i in sub], device=device, dtype=torch.float32)
                S[sub] = rows / scale[:, None]
            else:
                lp = answer_logprobs(self.model, item, [comps[i] for i in sub], device, cfg)
                a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
                (GRAD_SCALE * (a * lp).sum() / G).backward()
        return S

    def _loop(self, item, comps, nz):
        G = len(comps)
        S = torch.zeros(G, sum(p.numel() for p in self.params), device=self.device)
        for i in nz:
            zero_grad(self.params)
            lp = answer_logprobs(self.model, item, [comps[i]], self.device, self.cfg)
            (GRAD_SCALE * lp.sum()).backward()
            S[i] = flat_grad(self.params)
        zero_grad(self.params)
        return S


# ---------------------------------------------------------------- probe
def probe_gradient(model, gen, probe, G, depth, device, cfg, tm, comp):
    """Mean policy gradient over the probe prompts, also split into two disjoint halves of the
    questions (h1 = first half, h2 = second half). gT = (n1 h1 + n2 h2) / M."""
    params = set_grad_depth(model, depth)
    gg = GroupGrad(model, params, device, cfg)
    t0 = time.time()
    with tm("gen"):
        comps = gen.generate([x["ids"] for x in probe], G, cfg["max_new"])
    add(comp, "score_probe", gen_s=time.time() - t0, **_gen_counts([x["ids"] for x in probe], comps, G))
    n = sum(p.numel() for p in params)
    M = len(probe); n1 = M // 2
    h = [torch.zeros(n, device=device), torch.zeros(n, device=device)]
    ps, zero = [], 0
    t0 = time.time()
    with tm("bwd"):
        for qi, (x, cs) in enumerate(zip(probe, comps)):
            r = rewards_item(gen, cs, x, cfg.get("smoke_reward", False)); ps.append(float(r.mean()))
            g, _, nb, nt = gg(x, cs, r)
            add(comp, "score_probe", bwd_seqs=nb, bwd_tokens=nt)
            if g is None:
                zero += 1; continue
            if qi < n1:
                h[0] += g / max(n1, 1)
            else:
                h[1] += g / max(M - n1, 1)
    add(comp, "score_probe", bwd_s=time.time() - t0)
    gT = (n1 * h[0] + (M - n1) * h[1]) / M
    set_grad_depth(model, None)
    info = dict(probe_reward=float(np.mean(ps)), probe_zero_frac=zero / M, probe_n1=n1, probe_n2=M - n1,
                probe_half_cos=float(h[0] @ h[1] / (h[0].norm() * h[1].norm() + 1e-30)))
    return gT, h[0], h[1], np.array(ps), info


# ---------------------------------------------------------------- pool scoring
def score_pool(model, gen, pool, dirs, G, depth, device, cfg, tm, comp, need_grad=True, sketch=None):
    """Every pool prompt: G answers -> rewards, lengths; with need_grad also the RLOO gradient,
    its norm and dot with dirs[0], per-answer projections on all `dirs` (P directions) and the
    per-answer Gram matrix. Returns numpy arrays (Q, ...)."""
    Q = len(pool)
    t0 = time.time()
    with tm("gen"):
        comps = gen.generate([x["ids"] for x in pool], G, cfg["max_new"])
    add(comp, "score_cand", gen_s=time.time() - t0, **_gen_counts([x["ids"] for x in pool], comps, G))
    out = dict(r=np.zeros((Q, G), np.int8), lens=np.zeros((Q, G), np.int32), trunc=np.zeros((Q, G), np.int8))
    eos = set(getattr(model, "eos_ids", []))
    for q, (x, cs) in enumerate(zip(pool, comps)):
        out["r"][q] = rewards_item(gen, cs, x, cfg.get("smoke_reward", False))
        out["lens"][q] = [len(c) for c in cs]
        out["trunc"][q] = [int(len(c) >= cfg["max_new"] and (not c or c[-1] not in eos)) for c in cs]
    if not need_grad:
        return out
    params = set_grad_depth(model, depth)
    gg = GroupGrad(model, params, device, cfg)
    P = len(dirs)
    D = torch.stack([d.float() for d in dirs])                       # (P, n)
    out.update(dot=np.zeros(Q), norm=np.zeros(Q), t=np.zeros((Q, G, P), np.float32),
               gram=np.zeros((Q, G, G), np.float32))
    if sketch is not None:
        out["sketch"] = np.zeros((Q, sketch.dim), np.float16)
    t0 = time.time()
    with tm("bwd"):
        for q, (x, cs) in enumerate(zip(pool, comps)):
            g, S, nb, nt = gg(x, cs, out["r"][q].astype(float), per_answer=True)
            add(comp, "score_cand", bwd_seqs=nb, bwd_tokens=nt)
            if g is None:
                continue
            out["dot"][q] = float(g @ D[0]); out["norm"][q] = float(g.norm())
            out["t"][q] = (S @ D.T).cpu().numpy()
            out["gram"][q] = (S @ S.T).cpu().numpy()
            if sketch is not None:
                out["sketch"][q] = sketch(g).cpu().numpy().astype(np.float16)
    add(comp, "score_cand", bwd_s=time.time() - t0)
    set_grad_depth(model, None)
    return out


# ---------------------------------------------------------------- training
def train_step(model, gen, opt, scaler, items, device, cfg, comp):
    """One RLOO step (same objective as rl.train_step) with per-item rewards and counters."""
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    t0 = time.time()
    comps = gen.generate([x["ids"] for x in items], cfg["G"], cfg["max_new"])
    add(comp, "train", gen_s=time.time() - t0, **_gen_counts([x["ids"] for x in items], comps, cfg["G"]))
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    rs, active, R = [], 0, []
    for x, cs in zip(items, comps):
        r = rewards_item(gen, cs, x, cfg.get("smoke_reward", False)); rs.append(r.mean()); R.append(r.astype(int).tolist())
        adv = loo_advantages(r)
        G = len(cs)
        nz = [i for i in range(G) if adv[i] != 0]
        active += bool(nz)
        add(comp, "train", bwd_seqs=len(nz), bwd_tokens=int(sum(len(x["ids"]) + len(cs[i]) for i in nz)))
        for s in range(0, len(nz), cfg["micro"]):
            sub = nz[s:s + cfg["micro"]]
            lp = answer_logprobs(model, x, [cs[i] for i in sub], device, cfg)
            a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
            norm = 1.0 if cfg.get("loss_agg", "sum") == "tok" else cfg["max_new"]   # tok: already per token
            loss = -(a * lp).sum() / G / len(items) / norm
            scaler.scale(loss).backward()
    gnorm = None
    if active:
        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg["clip"]))
        scaler.step(opt)
        scaler.update()
        gen.weights_changed()
    add(comp, "train", bwd_s=time.time() - t0)
    lens = [[len(c) for c in cs] for cs in comps]
    return dict(train_reward=float(np.mean(rs)), active_frac=active / len(items), grad_norm=gnorm,
                prompt_rewards=[float(v) for v in rs], answer_rewards=R, answer_lens=lens,
                mean_len=float(np.mean([l for ls in lens for l in ls])))


# ---------------------------------------------------------------- evaluation
def evaluate(gen, sets, max_new, comp=None, smoke=False):
    """Greedy accuracy on several sets {name: items}. Returns {name: (acc, [0/1 per item])}."""
    names = list(sets)
    prompts = [x["ids"] for n in names for x in sets[n]]
    t0 = time.time()
    comps = gen.generate(prompts, 1, max_new, greedy=True)
    if comp is not None:
        add(comp, "eval", gen_s=time.time() - t0, **_gen_counts(prompts, comps, 1))
    out, i = {}, 0
    for n in names:
        corr = []
        for x in sets[n]:
            c = comps[i][0]; i += 1
            corr.append(int(rewards_item(gen, [c], x, smoke)[0]))
        out[n] = (float(np.mean(corr)) if corr else float("nan"), corr)
    return out
