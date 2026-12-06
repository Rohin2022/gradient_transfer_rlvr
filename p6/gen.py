"""Prompts, answer checking (the verifiable reward), batched generation and GSM8K
test accuracy.

Generation backends
  "vllm": fast. The current LoRA adapter is saved to disk and handed to vLLM as a
          LoRARequest each time the weights change (a few MB, well under a second).
  "hf"  : Hugging Face generate with big left-padded batches. Slower, always works.
  "auto": try vLLM; if it is missing or fails to start, use HF. If vLLM fails later
          during a run, the run switches to HF and keeps going.
Sampling uses the model's own distribution by default (temperature 1, no top-k/top-p, no
repetition penalty), so the samples match the policy whose log-probs we differentiate.
get_generator(temperature=, top_p=) changes this (GradAlign samples at 0.7 / 0.95).
"""
import os
import re

import numpy as np
import torch


def _setup_vllm_env():
    """Set before vLLM is imported. FlashInfer's sampler compiles CUDA code on first use and
    fails on machines without nvcc ("Could not find nvcc ... cuda_home"), so it is switched off.
    FlashAttention is requested on Ampere/Hopper GPUs only (T4 cannot run it: vLLM picks its own)."""
    os.environ["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8:
        os.environ.setdefault("VLLM_ATTENTION_BACKEND", "FLASH_ATTN")


_setup_vllm_env()

from .common import autocast, amp_dtype
from .data import last_boxed

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."


# ---------------- prompts ----------------
def rl_prompt_ids(tok, question, max_prompt=512):
    if getattr(tok, "chat_template", None):
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok.encode(text, add_special_tokens=False)
    else:
        ids = tok.encode(f"Question: {question}\n{SYSTEM}\nAnswer:", add_special_tokens=False)
    return list(ids)[-max_prompt:]


# ---------------- answers and reward ----------------
_NUM = r"-?\d[\d,]*\.?\d*"


def extract_answer(text):
    """\\boxed{...} if present, else the number after '####', else the last number.
    Text after the model starts a new '### Instruction/Response' block is ignored."""
    text = re.split(r"\n?###\s*(?:Instruction|Response)", text)[0]
    b = last_boxed(text)
    if b is not None:
        m = re.findall(_NUM, b.replace("\\!", ""))
        return m[0] if m else b.strip()
    m = re.findall(r"####\s*\$?(" + _NUM + ")", text) or re.findall(_NUM, text)
    return m[-1] if m else None


def _num(s):
    try:
        return float(str(s).replace(",", "").replace("$", "").rstrip(".").strip())
    except ValueError:
        return None


def reward(text, answer):
    """1.0 if the final answer equals the reference number, else 0.0."""
    p = extract_answer(text)
    if p is None:
        return 0.0
    a, b = _num(p), _num(answer)
    if a is None or b is None:
        return float(str(p).strip() == str(answer).strip())
    return float(abs(a - b) < 1e-6 * max(1.0, abs(b)))


# ---------------- generation ----------------
SFT_STOPS = ["### Instruction", "### Response", "\n\n\n"]


class Generator:
    def __init__(self, model, tok, device, backend="auto", work_dir=".", gen_batch=512, vllm_mem=0.30,
                 max_model_len=2048, seed=0):
        self.model, self.tok, self.device = model, tok, device
        self.gen_batch, self.work_dir, self.version, self.synced = gen_batch, work_dir, 0, -1
        self.llm = None
        self.temperature, self.top_p = 1.0, 1.0       # sampling for non-greedy generation (set by get_generator)
        self.backend = "hf"
        if backend in ("auto", "vllm") and device.type == "cuda" and model.model_name != "tiny-random":
            try:
                self._start_vllm(vllm_mem, max_model_len, seed)
                self.backend = "vllm"
            except Exception as e:                     # noqa: BLE001
                if backend == "vllm":
                    raise
                print(f"[gen] vLLM not used ({type(e).__name__}: {str(e)[:200]}); using HF generate", flush=True)
        print(f"[gen] backend = {self.backend}", flush=True)

    # ---- vLLM ----
    def _start_vllm(self, mem, max_len, seed):
        _setup_vllm_env()
        import vllm
        from vllm import LLM
        print(f"[gen] vLLM {vllm.__version__}: attention backend request = "
              f"{os.environ.get('VLLM_ATTENTION_BACKEND', 'vLLM default')}, FlashInfer sampler off "
              f"(VLLM_USE_FLASHINFER_SAMPLER={os.environ['VLLM_USE_FLASHINFER_SAMPLER']})", flush=True)
        r = self.model.peft_config["default"].r
        dt = "bfloat16" if amp_dtype(self.device) == torch.bfloat16 else "float16"
        kw = dict(model=self.model.model_name, enable_lora=True, max_lora_rank=max(8, r), max_loras=1,
                  gpu_memory_utilization=mem, dtype=dt, seed=seed, max_model_len=max_len,
                  enable_prefix_caching=True)
        try:
            self.llm = LLM(**kw, generation_config="vllm")   # ignore the model's top_k/top_p defaults
        except TypeError:
            self.llm = LLM(**kw)

    def weights_changed(self):
        self.version += 1

    def _lora_request(self):
        from vllm.lora.request import LoRARequest
        path = os.path.join(self.work_dir, "vllm_adapter")
        if self.synced != self.version:
            self.model.save_pretrained(path)
            self.synced = self.version
        return LoRARequest(f"adapter_v{self.version}", self.version + 1, path)

    def _vllm(self, prompts, G, max_new, greedy, stops):
        from vllm import SamplingParams
        kw = dict(n=G, max_tokens=max_new, stop_token_ids=list(self.model.eos_ids), repetition_penalty=1.0,
                  top_p=1.0 if greedy else self.top_p, temperature=0.0 if greedy else self.temperature)
        if stops:
            kw["stop"] = stops
        sp = SamplingParams(**kw)
        outs = self.llm.generate([{"prompt_token_ids": p} for p in prompts], sp,
                                 lora_request=self._lora_request(), use_tqdm=False)
        eos = set(self.model.eos_ids)
        res = []
        for o in outs:
            comps = []
            for c in o.outputs:
                ids = list(c.token_ids)
                # keep the end token as part of the answer (it is an action), like the HF path
                if c.finish_reason == "stop" and not isinstance(c.stop_reason, str) and (not ids or ids[-1] not in eos):
                    ids.append(self.model.eos_ids[0])
                comps.append(ids)
            res.append(comps)
        return res

    # ---- HF ----
    @torch.no_grad()
    def _hf(self, prompts, G, max_new, greedy, stops):
        from transformers import StoppingCriteria, StoppingCriteriaList
        model, tok = self.model, self.tok
        was = model.training
        model.eval(); model.config.use_cache = True
        eos = set(model.eos_ids)
        per = max(1, self.gen_batch // G)
        order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
        res = [None] * len(prompts)
        c = 0
        while c < len(order):
            chunk = order[c:c + per]
            rows = [prompts[i] for i in chunk for _ in range(G)]
            T = max(len(p) for p in rows)
            ids = torch.full((len(rows), T), tok.pad_token_id, dtype=torch.long)
            att = torch.zeros((len(rows), T), dtype=torch.long)
            for r, p in enumerate(rows):
                ids[r, T - len(p):] = torch.tensor(p); att[r, T - len(p):] = 1
            ids, att = ids.to(self.device), att.to(self.device)
            kw = dict(do_sample=False) if greedy else dict(do_sample=True, temperature=self.temperature, top_p=self.top_p, top_k=0)
            sc = None
            if stops:
                class _Stop(StoppingCriteria):
                    def __call__(s, input_ids, scores, **k):
                        return torch.tensor([any(x in tok.decode(row[-12:], skip_special_tokens=True) for x in stops)
                                             for row in input_ids[:, T:]], device=input_ids.device)
                sc = StoppingCriteriaList([_Stop()])
            try:
                with autocast(self.device):
                    out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new,
                                         pad_token_id=tok.pad_token_id, eos_token_id=list(eos), use_cache=True,
                                         repetition_penalty=1.0, stopping_criteria=sc, **kw)
            except torch.cuda.OutOfMemoryError:
                if per == 1:
                    raise
                del ids, att; torch.cuda.empty_cache(); per = max(1, per // 2)
                print(f"[gen] out of memory: now {per * G} sequences per batch", flush=True)
                continue
            out = out[:, T:].tolist()
            for j, i in enumerate(chunk):
                comps = []
                for g in out[j * G:(j + 1) * G]:
                    cut = next((k for k, t in enumerate(g) if t in eos), None)
                    g = g[:cut + 1] if cut is not None else [t for t in g if t != tok.pad_token_id]
                    comps.append(g)
                res[i] = comps
            c += len(chunk)
        model.config.use_cache = False
        if was:
            model.train()
        return res

    def generate(self, prompts, G, max_new, greedy=False, stops=None):
        """prompts: list of token-id lists. Returns, per prompt, a list of G completions (token ids)."""
        if not prompts:
            return []
        if self.backend == "vllm":
            try:
                return self._vllm(prompts, G, max_new, greedy, stops)
            except Exception as e:                     # noqa: BLE001
                print(f"[gen] vLLM failed ({type(e).__name__}: {str(e)[:200]}); switching to HF", flush=True)
                self.backend = "hf"
                try:
                    del self.llm; self.llm = None; torch.cuda.empty_cache()
                except Exception:                      # noqa: BLE001
                    pass
        return self._hf(prompts, G, max_new, greedy, stops)

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def gsm8k_accuracy(gen, items, max_new, sft=False):
    """Greedy accuracy on `items` (each has "ids" = prompt token ids and "answer").
    Returns (accuracy, list of 0/1 per question)."""
    comps = gen.generate([x["ids"] for x in items], 1, max_new, greedy=True, stops=SFT_STOPS if sft else None)
    correct = [int(reward(gen.decode(c[0]), x["answer"])) for x, c in zip(items, comps)]
    return float(np.mean(correct)) if correct else float("nan"), correct


_CACHE = {}


def get_generator(model, tok, device, backend="auto", work_dir=".", gen_batch=512, vllm_mem=0.30,
                  max_model_len=2048, seed=0, temperature=1.0, top_p=1.0):
    """One generator (and one vLLM engine) per process and base model, reused across jobs:
    vLLM does not free GPU memory reliably when an engine is deleted. temperature / top_p apply to
    sampled (non-greedy) answers; 1.0 / 1.0 = the policy's own distribution (GradAlign: 0.7 / 0.95)."""
    key = (model.model_name, backend)
    g = _CACHE.get(key)
    if g is None:
        g = Generator(model, tok, device, backend, work_dir, gen_batch, vllm_mem, max_model_len, seed)
        _CACHE[key] = g
    else:
        g.model, g.tok, g.work_dir, g.gen_batch = model, tok, work_dir, gen_batch
    g.temperature, g.top_p = float(temperature), float(top_p)
    g.weights_changed()
    return g
