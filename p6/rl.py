"""RLVR pieces: leave-one-out advantages, policy-gradient backward, gradient scores
with a depth knob and separate group sizes for candidates and probe, and one RLOO
training step.

Notation (Project 6 spec)
  g_q = (1/G) sum_i A_i grad log pi(y_i | q),   A_i = r_i - mean_{j != i} r_j
  g_T = mean of g_q over the probe prompts (GSM8K train)
  dot score I_q = g_T . g_q,   cosine score C_q = I_q / (|g_T| |g_q|)
If all G rewards of a prompt are equal, every A_i = 0 and g_q = 0 exactly: those
prompts cost generation but no backward pass, and score 0.
"""
import numpy as np
import torch
import torch.nn.functional as F

from .common import autocast, flat_grad, zero_grad, set_grad_depth, GRAD_SCALE, Timer
from .gen import reward


def loo_advantages(r):
    r = np.asarray(r, dtype=float)
    G = len(r)
    return (G * r - r.sum()) / (G - 1)


def rewards_for(gen, comps, answer):
    return np.array([reward(gen.decode(c), answer) for c in comps])


def seq_logprobs(model, prompt, comps, device):
    """Sum of log pi(token) over each completion. Only completion positions go through
    the (large) vocabulary projection, to save memory."""
    base = model.get_base_model()
    rows = [prompt + c for c in comps]
    T = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), T), dtype=torch.long)
    att = torch.zeros((len(rows), T), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :len(r)] = torch.tensor(r); att[i, :len(r)] = 1
    ids, att = ids.to(device), att.to(device)
    with autocast(device):
        h = base.model(input_ids=ids, attention_mask=att).last_hidden_state
    P = len(prompt)
    hs, tg, owner = [], [], []
    for i, c in enumerate(comps):
        if c:
            hs.append(h[i, P - 1:P - 1 + len(c)]); tg.append(ids[i, P:P + len(c)]); owner += [i] * len(c)
    if not hs:
        return torch.zeros(len(comps), device=device)
    with autocast(device):
        logits = base.lm_head(torch.cat(hs))
    lp = -F.cross_entropy(logits.float(), torch.cat(tg), reduction="none")
    return torch.zeros(len(comps), device=device).index_add(0, torch.tensor(owner, device=device), lp)


def pg_backward(model, prompt, comps, adv, device, micro, scale):
    """Accumulates grad of scale * (1/G) sum_i A_i log pi(y_i). Skips A_i = 0."""
    G = len(comps)
    nz = [i for i in range(G) if adv[i] != 0]
    for s in range(0, len(nz), micro):
        sub = nz[s:s + micro]
        lp = seq_logprobs(model, prompt, [comps[i] for i in sub], device)
        a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
        (scale * (a * lp).sum() / G).backward()
    return len(nz) > 0


def group_grad(model, params, item, comps, rewards, device, cfg):
    """Flat policy-gradient estimate for one group of answers (None if all rewards equal)."""
    adv = loo_advantages(rewards)
    while True:
        zero_grad(params)
        try:
            active = pg_backward(model, item["ids"], comps, adv, device, cfg["micro"], GRAD_SCALE)
            break
        except torch.cuda.OutOfMemoryError:
            zero_grad(params); torch.cuda.empty_cache()
            if cfg["micro"] == 1:
                raise
            cfg["micro"] = max(1, cfg["micro"] // 2)
            print(f"[oom] backward: micro -> {cfg['micro']}", flush=True)
    g = flat_grad(params) if active else None
    zero_grad(params)
    return g


def probe_gradient(model, gen, probe, G, depth, device, cfg, tm):
    """Mean policy gradient over the probe prompts with G answers each."""
    params = set_grad_depth(model, depth)
    with tm("gen"):
        comps = gen.generate([x["ids"] for x in probe], G, cfg["max_new"])
    gT, rs = None, []
    with tm("bwd"):
        for x, cs in zip(probe, comps):
            r = rewards_for(gen, cs, x["answer"]); rs.append(r.mean())
            g = group_grad(model, params, x, cs, r, device, cfg)
            if g is not None:
                gT = g / len(probe) if gT is None else gT + g / len(probe)
    if gT is None:
        gT = torch.zeros(sum(p.numel() for p in params), device=device)
    set_grad_depth(model, None)
    return gT, float(np.mean(rs))


class CountSketch:
    """Fixed random projection of a flat gradient to `dim` numbers (bucket hashing with random
    signs). Inner products between sketches are unbiased estimates of the true inner products,
    so saved sketches let us re-score candidates against other probes later without retraining."""
    def __init__(self, n, dim, device, seed=12345):
        gen = torch.Generator().manual_seed(seed)
        self.dim = dim
        self.bucket = torch.randint(0, dim, (n,), generator=gen).to(device)
        self.sign = (torch.randint(0, 2, (n,), generator=gen).float() * 2 - 1).to(device)

    def __call__(self, g):
        out = torch.zeros(self.dim, device=g.device, dtype=torch.float32)
        return out.index_add_(0, self.bucket, g.float() * self.sign)


def score_pool(model, gen, pool, gT, G, depth, device, cfg, tm, need_grad=True, sketch=None):
    """For every pool prompt: G answers -> rewards, learnability p(1-p) and (if need_grad)
    dot and cosine with the probe gradient gT (which must use the same depth).
    With `sketch`, also returns out["sketch"]: a (Q, dim) float16 sketch of each candidate gradient."""
    params = set_grad_depth(model, depth) if need_grad else None
    with tm("gen"):
        comps = gen.generate([x["ids"] for x in pool], G, cfg["max_new"])
    Q = len(pool)
    out = dict(p=np.zeros(Q), dot=np.zeros(Q), cos=np.zeros(Q), norm=np.zeros(Q))
    gTn = float(gT.norm()) if gT is not None else 0.0
    if sketch is not None and need_grad:
        out["sketch"] = np.zeros((Q, sketch.dim), np.float16)
    with tm("bwd"):
        for q, (x, cs) in enumerate(zip(pool, comps)):
            r = rewards_for(gen, cs, x["answer"]); out["p"][q] = r.mean()
            if need_grad:
                g = group_grad(model, params, x, cs, r, device, cfg)
                if g is not None:
                    out["dot"][q] = float(g @ gT); out["norm"][q] = float(g.norm())
                    if "sketch" in out:
                        out["sketch"][q] = sketch(g).cpu().numpy().astype(np.float16)
    out["cos"] = np.where(out["norm"] > 0, out["dot"] / (out["norm"] * gTn + 1e-30), 0.0)
    out["learn"] = out["p"] * (1 - out["p"])
    if need_grad:
        set_grad_depth(model, None)
    return out


@torch.no_grad()
def question_embeddings(model, items, device, bs=64):
    """Mean last-layer hidden state of each prompt (no gradients). Used by the cheap
    'embedding similarity' baseline."""
    base = model.get_base_model()
    model.eval()
    out = []
    for i in range(0, len(items), bs):
        rows = [x["ids"] for x in items[i:i + bs]]
        T = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), T), dtype=torch.long); att = torch.zeros((len(rows), T), dtype=torch.long)
        for j, r in enumerate(rows):
            ids[j, :len(r)] = torch.tensor(r); att[j, :len(r)] = 1
        ids, att = ids.to(device), att.to(device)
        with autocast(device):
            h = base.model(input_ids=ids, attention_mask=att).last_hidden_state.float()
        e = (h * att[..., None]).sum(1) / att.sum(1, keepdim=True)
        out.append(F.normalize(e, dim=-1).cpu())
    model.train()
    return torch.cat(out)


def train_step(model, gen, opt, scaler, items, device, cfg):
    """One RLOO step: G answers per prompt, leave-one-out advantages, token-sum objective
    divided by max_new (a constant, so long answers are not up-weighted per token)."""
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    comps = gen.generate([x["ids"] for x in items], cfg["G"], cfg["max_new"])
    opt.zero_grad(set_to_none=True)
    rs, active = [], 0
    for x, cs in zip(items, comps):
        r = rewards_for(gen, cs, x["answer"]); rs.append(r.mean())
        adv = loo_advantages(r)
        G = len(cs)
        nz = [i for i in range(G) if adv[i] != 0]
        active += bool(nz)
        for s in range(0, len(nz), cfg["micro"]):
            sub = nz[s:s + cfg["micro"]]
            lp = seq_logprobs(model, x["ids"], [cs[i] for i in sub], device)
            a = torch.tensor([adv[i] for i in sub], device=device, dtype=lp.dtype)
            loss = -(a * lp).sum() / G / len(items) / cfg["max_new"]
            scaler.scale(loss).backward()
    if active:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, cfg["clip"])
        scaler.step(opt)
        scaler.update()
        gen.weights_changed()
    return dict(train_reward=float(np.mean(rs)), active_frac=active / len(items),
                prompt_rewards=[float(v) for v in rs],
                mean_len=float(np.mean([len(c) for cs in comps for c in cs])))
