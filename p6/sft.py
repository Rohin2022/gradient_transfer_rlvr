"""SFT pieces: response-only loss, depth-limited loss-gradient scores against a GSM8K
probe, and one training step."""
import numpy as np
import torch
import torch.nn.functional as F

from .common import autocast, flat_grad, zero_grad, set_grad_depth, GRAD_SCALE


def encode(tok, ex, max_len):
    p = tok.encode(ex["prompt"], add_special_tokens=False)
    r = tok.encode(ex["response"], add_special_tokens=False) + [tok.eos_token_id]
    p = p[-(max_len // 2):] if len(p) + len(r) > max_len else p
    ids = (p + r)[:max_len]
    labels = ([-100] * len(p) + r)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id, device):
    T = max(len(b["input_ids"]) for b in batch)
    ids = torch.full((len(batch), T), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), T), -100, dtype=torch.long)
    att = torch.zeros((len(batch), T), dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["input_ids"])
        ids[i, :n] = torch.tensor(b["input_ids"]); lab[i, :n] = torch.tensor(b["labels"]); att[i, :n] = 1
    return ids.to(device), lab.to(device), att.to(device)


def per_example_loss(model, ids, lab, att, device):
    """Mean response-token NLL per example (vocab projection only at response tokens)."""
    base = model.get_base_model()
    with autocast(device):
        h = base.model(input_ids=ids, attention_mask=att).last_hidden_state
    tgt = lab[:, 1:]
    mask = tgt != -100
    with autocast(device):
        logits = base.lm_head(h[:, :-1][mask])
    nll = F.cross_entropy(logits.float(), tgt[mask], reduction="none")
    row = mask.nonzero()[:, 0]
    tot = torch.zeros(ids.shape[0], device=device).index_add_(0, row, nll)
    return tot / mask.sum(1).clamp(min=1)


def probe_gradient(model, enc_probe, depth, device, pad_id, bs=16):
    params = set_grad_depth(model, depth)
    zero_grad(params)
    for i in range(0, len(enc_probe), bs):
        ids, lab, att = collate(enc_probe[i:i + bs], pad_id, device)
        # descent direction of the probe loss: -grad (so a positive dot means "helps the probe")
        (-per_example_loss(model, ids, lab, att, device).sum() / len(enc_probe) * GRAD_SCALE).backward()
    g = flat_grad(params)
    zero_grad(params)
    set_grad_depth(model, None)
    return g


def score_pool(model, enc_pool, gT, depth, device, pad_id):
    """dot and cosine between each pool example's (negative) loss gradient and gT."""
    params = set_grad_depth(model, depth)
    Q = len(enc_pool)
    dots, norms = np.zeros(Q), np.zeros(Q)
    gTn = float(gT.norm())
    for i, ex in enumerate(enc_pool):
        ids, lab, att = collate([ex], pad_id, device)
        (-per_example_loss(model, ids, lab, att, device)[0] * GRAD_SCALE).backward()
        g = flat_grad(params)
        dots[i] = float(g @ gT); norms[i] = float(g.norm())
        zero_grad(params)
    set_grad_depth(model, None)
    return dict(dot=dots, cos=dots / (norms * gTn + 1e-30), norm=norms)


def train_step(model, opt, scaler, batch, device, pad_id, clip):
    ids, lab, att = collate(batch, pad_id, device)
    loss = per_example_loss(model, ids, lab, att, device).mean()
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for n, p in model.named_parameters() if "lora_" in n], clip)
    scaler.step(opt); scaler.update()
    return loss.item()
