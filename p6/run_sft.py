"""One SFT job: select training examples from an Alpaca-style pool by gradient similarity
to a GSM8K probe, rescoring every R steps with the top `depth` blocks. Resumes.

Method "random" trains on uniform batches from the whole pool (the baseline).
Method "grad" keeps the top `top_frac` of the pool by cosine (or dot) score and draws
batches from it until the next rescore.
"""
import json
import os
import time

import numpy as np
import torch

from . import common as C
from . import data as D
from . import sft
from .gen import get_generator, gsm8k_accuracy

SFT_DEFAULTS = dict(
    model="Qwen/Qwen2.5-0.5B", data="real", data_seed=0, seed=0,
    pool_size=1000, pool_gsm_frac=0.05, probe_size=64, test_size=0, max_len=512, eval_max_new=320,
    batch=16, steps=150, lr=1e-4, clip=1.0, lora_r=8, lora_alpha=16,
    method="random", depth=None, R=10, top_frac=0.1, score="cos",
    backend="auto", gen_batch=512, vllm_mem=0.30, ckpt_every=10,
)


def job_name(cfg):
    if cfg["method"] == "random":
        s = "random"
    else:
        d = "all" if cfg["depth"] is None else cfg["depth"]
        s = f"grad_d{d}_R{cfg['R']}_top{cfg['top_frac']}" + ("" if cfg["score"] == "cos" else f"_{cfg['score']}")
    return s + (f"_{cfg['tag']}" if cfg.get("tag") else "") + f"_s{cfg['seed']}"


def run(cfg_over, root):
    cfg = dict(SFT_DEFAULTS); cfg.update(cfg_over)
    name = job_name(cfg)
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.json")):
        print("already done:", name); return json.load(open(os.path.join(out, "summary.json")))
    C.write_json(os.path.join(out, "config.json"), cfg)
    device = C.get_device()
    C.seed_all(cfg["seed"])
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, test = D.sft_sets(cfg)
    enc_pool = [sft.encode(tok, x, cfg["max_len"]) for x in pool]
    enc_probe = [sft.encode(tok, x, cfg["max_len"]) for x in probe]
    for x in test:
        x["ids"] = tok.encode(x["prompt"], add_special_tokens=False)
    gen = get_generator(model, tok, device, cfg["backend"], out, cfg["gen_batch"], cfg["vllm_mem"], 2048, cfg["seed"])
    params = C.trainable_lora(model)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    scaler = C.make_scaler(device)
    ck, mpath = os.path.join(out, "ckpt.pt"), os.path.join(out, "metrics.jsonl")
    pad = tok.pad_token_id
    state = C.load_ckpt(ck, model, opt, scaler)
    base_path = os.path.join(root, f"base_acc_{cfg['model'].replace('/', '_')}_{len(test)}_{cfg['eval_max_new']}.json")
    if state is None:
        if os.path.exists(base_path):
            base = json.load(open(base_path))
        else:
            acc, corr = gsm8k_accuracy(gen, test, cfg["eval_max_new"], sft=True)
            base = dict(acc=acc, correct=corr); C.write_json(base_path, base)
        print(f"[{name}] base GSM8K test accuracy {base['acc']:.4f}", flush=True)
        state = dict(step=0, selected=None, last_score=-10**9, score_s=0.0, train_s=0.0, n_rescores=0,
                     base_acc=base["acc"])
    else:
        print(f"[{name}] resuming at step {state['step']}", flush=True)
    Q = len(pool)
    k = max(cfg["batch"], int(round(cfg["top_frac"] * Q)))
    while state["step"] < cfg["steps"]:
        step = state["step"]
        if cfg["method"] == "grad" and step - state["last_score"] >= cfg["R"]:
            C.sync(device); t0 = time.time()
            model.eval()
            gT = sft.probe_gradient(model, enc_probe, cfg["depth"], device, pad)
            sc = sft.score_pool(model, enc_pool, gT, cfg["depth"], device, pad)
            model.train()
            C.sync(device); dt = time.time() - t0
            s = sc[cfg["score"]] + 1e-12 * np.random.rand(Q)
            sel = np.argsort(-s)[:k]
            state.update(selected=sel.tolist(), last_score=step, score_s=state["score_s"] + dt,
                         n_rescores=state["n_rescores"] + 1)
            np.savez_compressed(os.path.join(out, f"scores_step{step}.npz"), **sc)
            share = float(np.mean([pool[i]["source"] == "gsm8k" for i in sel]))
            mathy = float(np.mean([D.looks_mathy(pool[i]) for i in sel]))
            C.log_jsonl(mpath, dict(step=step, rescore=True, score_s=dt, sel_gsm=share, sel_mathy=mathy))
            print(f"[{name}] step {step}: rescored in {dt:.0f}s; selected GSM8K {share:.2f}, math-like {mathy:.2f}",
                  flush=True)
        cand = state["selected"] if state["selected"] is not None else list(range(Q))
        idx = np.random.choice(cand, size=cfg["batch"], replace=len(cand) < cfg["batch"])
        C.sync(device); t0 = time.time()
        loss = sft.train_step(model, opt, scaler, [enc_pool[i] for i in idx], device, pad, cfg["clip"])
        C.sync(device); state["train_s"] += time.time() - t0
        state["step"] += 1
        gen.weights_changed()
        C.log_jsonl(mpath, dict(step=state["step"], loss=loss))
        if state["step"] % 25 == 0:
            print(f"[{name}] step {state['step']}/{cfg['steps']} loss {loss:.3f}", flush=True)
        if state["step"] % cfg["ckpt_every"] == 0 or state["step"] == cfg["steps"]:
            C.save_ckpt(ck, model, opt, scaler, state)
    acc, corr = gsm8k_accuracy(gen, test, cfg["eval_max_new"], sft=True)
    summ = dict(name=name, cell=name.rsplit("_s", 1)[0], seed=cfg["seed"], method=cfg["method"], depth=cfg["depth"],
                R=cfg["R"], top_frac=cfg["top_frac"], base_acc=state["base_acc"], final_acc=acc,
                gain=acc - state["base_acc"], n_test=len(test), score_seconds=state["score_s"],
                train_seconds=state["train_s"], n_rescores=state["n_rescores"], backend=gen.backend)
    C.write_json(os.path.join(out, "test_correct.json"), corr)
    C.write_json(os.path.join(out, "summary.json"), summ)
    if os.path.exists(ck):
        os.remove(ck)
    print(f"[{name}] DONE  GSM8K test {state['base_acc']:.4f} -> {acc:.4f}", flush=True)
    return summ
