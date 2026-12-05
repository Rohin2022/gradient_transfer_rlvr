"""Shared pieces: device and precision, model + LoRA loading, LoRA depth control,
seeding, JSON logging and atomic checkpoints.

Depth d = number of TOP transformer blocks whose LoRA weights get gradients when we
score. d = None (or d >= number of blocks) means all blocks.
"""
import json
import os
import random
import re
import time

import numpy as np
import torch


# ---------------- device and precision ----------------
def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def amp_dtype(device):
    """bf16 on H100/A100, fp16 on T4, None on CPU."""
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def autocast(device):
    dt = amp_dtype(device)
    return torch.autocast("cuda", dtype=dt, enabled=dt is not None) if device.type == "cuda" \
        else torch.autocast("cpu", enabled=False)


def make_scaler(device):
    """Loss scaling is only needed for fp16 (T4)."""
    return torch.amp.GradScaler("cuda", enabled=amp_dtype(device) == torch.float16)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


class Timer:
    def __init__(self, device):
        self.device, self.t = device, {}

    def __call__(self, key):
        timer = self

        class _C:
            def __enter__(s):
                sync(timer.device); s.t0 = time.time()

            def __exit__(s, *a):
                sync(timer.device); timer.t[key] = timer.t.get(key, 0.0) + time.time() - s.t0
        return _C()


# ---------------- tiny offline tokenizer (smoke tests only) ----------------
class ByteTokenizer:
    eos_token_id = 256
    pad_token_id = 257
    vocab_size = 258
    chat_template = None
    name_or_path = "tiny-random"

    def encode(self, text, add_special_tokens=False):
        return list(text.encode("utf-8"))

    def decode(self, ids, skip_special_tokens=True):
        return bytes([i for i in ids if i < 256]).decode("utf-8", errors="ignore")


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(model_name, seed, device, lora_r=8, lora_alpha=16):
    """Returns (peft model, tokenizer). Weights stay fp32; compute runs under autocast."""
    from peft import LoraConfig, get_peft_model
    if model_name == "tiny-random":
        from transformers import Qwen2Config, Qwen2ForCausalLM
        tok = ByteTokenizer()
        mc = Qwen2Config(vocab_size=tok.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                         tie_word_embeddings=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
        torch.manual_seed(1234)                       # same "base model" for every seed
        model = Qwen2ForCausalLM(mc)
        eos_ids = [tok.eos_token_id]
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_name)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
        except TypeError:                              # older transformers
            model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
        eos = {tok.eos_token_id}
        ge = getattr(model, "generation_config", None)
        if ge is not None and ge.eos_token_id is not None:
            eos |= set(ge.eos_token_id if isinstance(ge.eos_token_id, list) else [ge.eos_token_id])
        for t in ("<|im_end|>", "<|endoftext|>"):
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != tok.unk_token_id:
                eos.add(i)
        eos_ids = sorted(e for e in eos if e is not None)
    lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=LORA_TARGETS,
                      bias="none", task_type="CAUSAL_LM")
    torch.manual_seed(seed)                            # seed changes the LoRA init (B = 0, so the start model is the same)
    model = get_peft_model(model, lcfg).to(device)
    model.config.use_cache = False
    model.eos_ids = eos_ids
    model.model_name = model_name
    return model, tok


# ---------------- LoRA bookkeeping and depth ----------------
def lora_params_by_layer(model):
    out = {}
    for n, p in model.named_parameters():
        if "lora_" in n:
            m = re.search(r"layers\.(\d+)\.", n)
            out.setdefault(int(m.group(1)), []).append((n, p))
    return out


def n_layers(model):
    return max(lora_params_by_layer(model)) + 1


GRAD_MODE = "lora"    # "full": scoring gradients cover every base-model weight instead of the LoRA adapters


def set_grad_mode(mode):
    """'lora' (default): gradients over the LoRA A/B matrices. 'full': gradients over all
    base-model weights (embeddings / tied output head, attention, MLP, norms), as in GradAlign.
    With LoRA B = 0 (or a loaded LoRA checkpoint) this is the full gradient at the current
    (merged) weights. Only for scoring; training still updates the LoRA adapters."""
    global GRAD_MODE
    assert mode in ("lora", "full"), mode
    GRAD_MODE = mode


def set_grad_depth(model, depth):
    """Only LoRA params in the top `depth` blocks require grad (None = all).
    Returns the list of params that require grad, in layer order. Autograd then stops
    at block L - depth, so shallow scoring really is cheaper.
    In 'full' grad mode (set_grad_mode) and depth None: every base weight requires grad and the
    LoRA params do not; set_grad_mode('lora') + set_grad_depth(model, None) restores training."""
    if GRAD_MODE == "full" and depth is None:
        params = []
        for n, p in model.named_parameters():
            full = "lora_" not in n
            p.requires_grad_(full)
            if full:
                params.append(p)
        return params
    assert GRAD_MODE == "lora", "full-gradient mode supports depth=None only"
    by = lora_params_by_layer(model)
    L = len(by)
    depth = None if (depth is None or depth >= L) else depth
    keep = set(range(L - depth, L)) if depth else set(range(L))
    params = []
    for i in sorted(by):
        for _, p in by[i]:
            p.requires_grad_(i in keep)
            if i in keep:
                params.append(p)
    return params


def trainable_lora(model):
    set_grad_depth(model, None)
    return [p for n, p in model.named_parameters() if "lora_" in n]


GRAD_SCALE = 64.0     # multiplies scoring losses so fp16/bf16 grads do not underflow; divided out here


def flat_grad(params):
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1).float()
                      for p in params]) / GRAD_SCALE


def zero_grad(params):
    for p in params:
        p.grad = None


# ---------------- logging and checkpoints ----------------
def log_jsonl(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec, default=float) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                               # a line cut off by a crash
    return out


def write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def save_ckpt(path, model, opt, scaler, state):
    """LoRA weights + optimizer + RNG + run state, written atomically."""
    lora = {n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}
    blob = dict(lora=lora, opt=opt.state_dict(), scaler=scaler.state_dict(), state=state,
                rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                         cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(blob, tmp)
    os.replace(tmp, path)


def load_ckpt(path, model, opt, scaler):
    if not os.path.exists(path):
        return None
    blob = torch.load(path, map_location="cpu", weights_only=False)
    named = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in blob["lora"].items():
            named[n].copy_(v.to(named[n].device))
    opt.load_state_dict(blob["opt"])
    try:
        scaler.load_state_dict(blob["scaler"])
    except Exception:                                  # noqa: BLE001  (scaler disabled on this GPU type)
        pass
    r = blob["rng"]
    random.setstate(r["py"]); np.random.set_state(r["np"]); torch.set_rng_state(r["torch"])
    if r.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(r["cuda"])
        except Exception:                              # noqa: BLE001
            pass
    return blob["state"]
