"""One RLVR training job with prompt selection. Resumes from its checkpoint.

Methods
  random : batches drawn uniformly from the whole pool.
  learn  : every R steps, score each pool prompt by learnability p(1-p) from candG answers
           (no backward pass) and train on the top `top_frac`.
  embed  : no-gradient similarity: cosine between the prompt's mean hidden state and the
           mean probe embedding, computed once at step 0. Train on the top `top_frac`.
  grad   : every R steps, probe gradient g_T (probeG answers per probe prompt, top `depth`
           blocks; averaged with earlier rescores by `probe_ema`) and candidate gradients
           (candG answers); train on the top `top_frac` by cosine (or dot).
  grad_learn : hybrid. Keep only prompts whose current success rate p is inside `p_band`
           (default 0.2 < p < 0.8, from the same candG answers), then rank them by the
           gradient score. Same cost as grad.
  learn_random : cheap baseline for the hybrid: every R steps keep the prompts with p inside
           `p_band` (no backward pass) and draw batches uniformly from them.
"""
import json
import os
import time

import numpy as np
import torch

from . import common as C
from . import data as D
from .gen import get_generator, rl_prompt_ids, gsm8k_accuracy
from . import rl

RL_DEFAULTS = dict(
    model="Qwen/Qwen2.5-0.5B-Instruct", data="real", data_seed=0, seed=0,
    pool_size=512, pool_gsm_frac=0.3, math_max_level=5, probe_size=64, test_size=0,
    max_prompt=512, max_new=400, eval_max_new=512,
    G=8, batch=16, steps=60, lr=5e-5, clip=1.0, micro=16, lora_r=8, lora_alpha=16,
    method="random", depth=None, R=10, candG=8, probeG=16, probe_ema=0.5, top_frac=0.15, score="cos", p_band=(0.2, 0.8),
    backend="auto", gen_batch=512, vllm_mem=0.30, eval_every=0, ckpt_every=5,
    save_every=10, sketch_dim=8192,   # LoRA snapshot every N steps; candidate-gradient sketch size (0 = off)
)


def _ranks(x):
    r = np.empty(len(x)); r[np.argsort(x, kind="mergesort")] = np.arange(len(x)); return r


def _spearman(a, b):
    ra, rb = _ranks(a) - (len(a) - 1) / 2, _ranks(b) - (len(b) - 1) / 2
    d = float(np.sqrt((ra @ ra) * (rb @ rb)))
    return float(ra @ rb / d) if d > 0 else float("nan")


def _cos(a, b):
    a, b = a.flatten().float(), b.flatten().float()
    return float(a @ b / (a.norm() * b.norm() + 1e-30))


def _save_lora(path, model):
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if "lora_" in n}, path)


def job_name(cfg):
    m = cfg["method"]
    if m in ("grad", "grad_learn"):
        d = "all" if cfg["depth"] is None else cfg["depth"]
        s = f"{m}_d{d}_R{cfg['R']}_cG{cfg['candG']}_pG{cfg['probeG']}_top{cfg['top_frac']}"
        if cfg["probe_ema"]:
            s += f"_ema{cfg['probe_ema']}"
        if cfg["score"] != "cos":
            s += f"_{cfg['score']}"
        if m == "grad_learn":
            s += f"_p{cfg['p_band'][0]}-{cfg['p_band'][1]}"
    elif m == "learn_random":
        s = f"learnrand_R{cfg['R']}_cG{cfg['candG']}_p{cfg['p_band'][0]}-{cfg['p_band'][1]}"
    elif m == "learn":
        s = f"learn_R{cfg['R']}_cG{cfg['candG']}_top{cfg['top_frac']}"
    elif m == "embed":
        s = f"embed_top{cfg['top_frac']}"
    else:
        s = "random"
    return s + (f"_{cfg['tag']}" if cfg.get("tag") else "") + f"_s{cfg['seed']}"


def base_accuracy(gen, test, cfg, root):
    """Accuracy of the untrained model. The LoRA B matrices start at zero, so this is the
    same for every seed: computed once and cached in the output folder."""
    key = f"base_acc_{cfg['model'].replace('/', '_')}_{len(test)}_{cfg['eval_max_new']}.json"
    path = os.path.join(root, key)
    if os.path.exists(path):
        return json.load(open(path))
    acc, correct = gsm8k_accuracy(gen, test, cfg["eval_max_new"])
    C.write_json(path, dict(acc=acc, correct=correct))
    return dict(acc=acc, correct=correct)


def run(cfg_over, root):
    cfg = dict(RL_DEFAULTS); cfg.update(cfg_over)
    name = job_name(cfg)
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.json")):
        print("already done:", name); return json.load(open(os.path.join(out, "summary.json")))
    C.write_json(os.path.join(out, "config.json"), cfg)
    device = C.get_device()
    C.seed_all(cfg["seed"])
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, test = D.rl_sets(cfg)
    for x in probe + pool + test:
        x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
    for fname, items in (("pool.json", pool), ("probe.json", probe)):   # index -> question, for later analysis
        if not os.path.exists(os.path.join(out, fname)):
            C.write_json(os.path.join(out, fname), [dict(i=i, source=x.get("source", ""), question=x["question"],
                                                         answer=x["answer"]) for i, x in enumerate(items)])
    gen = get_generator(model, tok, device, cfg["backend"], out, cfg["gen_batch"], cfg["vllm_mem"],
                    max_model_len=cfg["max_prompt"] + max(cfg["max_new"], cfg["eval_max_new"]) + 8, seed=cfg["seed"])
    params = C.trainable_lora(model)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    scaler = C.make_scaler(device)
    ck = os.path.join(out, "ckpt.pt")
    mpath = os.path.join(out, "metrics.jsonl")
    state = C.load_ckpt(ck, model, opt, scaler)
    if state is None:
        base = base_accuracy(gen, test, cfg, root)
        state = dict(step=0, selected=None, gT=None, cost=dict(score_gen=0.0, score_bwd=0.0, score_seqs=0,
                     train=0.0, n_rescores=0), base_acc=base["acc"], evals=[], last_score=-10**9)
        C.log_jsonl(mpath, dict(step=0, test_acc=base["acc"], note="base model"))
        print(f"[{name}] base GSM8K test accuracy {base['acc']:.4f} on {len(test)} questions", flush=True)
    else:
        print(f"[{name}] resuming at step {state['step']}", flush=True)
        gen.weights_changed()
    Q = len(pool)
    k = max(cfg["batch"], int(round(cfg["top_frac"] * Q)))
    t_job = time.time()
    sketch = None
    state.setdefault("consist", []); state.setdefault("prev_score", None); state.setdefault("prev_gT_new", None)
    state.setdefault("train_counts", [0] * Q)

    while state["step"] < cfg["steps"]:
        step = state["step"]
        m = cfg["method"]
        # ---------- (re)score ----------
        rescore = m in ("learn", "learn_random", "grad", "grad_learn") and step - state["last_score"] >= cfg["R"]
        if m == "embed" and state["selected"] is None:
            E = rl.question_embeddings(model, pool, device); P = rl.question_embeddings(model, probe, device)
            s = (E @ torch.nn.functional.normalize(P.mean(0), dim=0)).numpy()
            state["selected"] = np.argsort(-s)[:k].tolist()
        if rescore:
            # full checkpoint (LoRA + optimizer + RNG + state) of the model BEFORE this rescore, so the
            # scoring or the rest of training can be redone from here without retraining
            C.save_ckpt(os.path.join(out, f"ckpt_before_rescore_step{step}.pt"), model, opt, scaler, state)
            tm = C.Timer(device)
            need = m not in ("learn", "learn_random")
            gT = None
            probe_info = {}
            if need:
                gT_new, probe_r = rl.probe_gradient(model, gen, probe, cfg["probeG"], cfg["depth"], device, cfg, tm)
                if state["gT"] is not None and cfg["probe_ema"]:
                    gT = cfg["probe_ema"] * state["gT"].to(device) + (1 - cfg["probe_ema"]) * gT_new
                else:
                    gT = gT_new
                if cfg["sketch_dim"] and sketch is None:
                    sketch = rl.CountSketch(gT_new.numel(), cfg["sketch_dim"], device)
                probe_info = dict(probe_reward=float(probe_r),
                                  probe_cos_prev_raw=_cos(gT_new.cpu(), state["prev_gT_new"]) if state["prev_gT_new"] is not None else None,
                                  probe_cos_prev_ema=_cos(gT.cpu(), state["gT"]) if state["gT"] is not None else None)
                torch.save(dict(step=step, gT_new=gT_new.detach().half().cpu(), gT=gT.detach().half().cpu(), **probe_info),
                           os.path.join(out, f"probe_step{step}.pt"))
                state["prev_gT_new"] = gT_new.detach().cpu()
                state["gT"] = gT.cpu()
            sc = rl.score_pool(model, gen, pool, gT, cfg["candG"], cfg["depth"], device, cfg, tm, need_grad=need,
                               sketch=sketch)
            lo, hi = cfg["p_band"]
            inband = (sc["p"] > lo) & (sc["p"] < hi)
            if m == "learn":
                s = sc["learn"]
            elif m == "learn_random":
                s = np.where(inband, 0.0, -1.0)
            else:
                s = sc[cfg["score"]].copy()
                if m == "grad_learn":
                    s = np.where(inband, s, s - 1e6)     # out-of-band prompts only fill up if too few are in band
            s = s + 1e-9 * np.random.rand(Q)                   # random tie-break (many prompts score exactly 0)
            sel = np.argsort(-s)[:k]
            if m == "learn_random" and inband.sum() >= cfg["batch"]:
                sel = np.flatnonzero(inband)               # all in-band prompts, uniformly
            prev_sel, prev_s = state["selected"], state["prev_score"]
            cons = dict(step=step, k=int(len(sel)))
            if prev_sel is not None:
                ov = len(set(sel.tolist()) & set(prev_sel))
                cons.update(overlap_prev=ov / len(sel), jaccard_prev=ov / len(set(sel.tolist()) | set(prev_sel)))
            if prev_s is not None:
                cons["spearman_prev"] = _spearman(s, np.asarray(prev_s))
            if state["consist"]:
                first = state["consist"][0]["selected"]
                cons["overlap_first"] = len(set(sel.tolist()) & set(first)) / len(sel)
            cons.update(probe_info)
            state["consist"].append(dict(cons, selected=sel.tolist()))
            C.log_jsonl(os.path.join(out, "selection.jsonl"), dict(cons, selected=sel.tolist(),
                                                                  selected_p=sc["p"][sel].tolist()))
            state["prev_score"] = s.tolist()
            state["selected"] = sel.tolist(); state["last_score"] = step
            c = state["cost"]
            c["score_gen"] += tm.t.get("gen", 0); c["score_bwd"] += tm.t.get("bwd", 0); c["n_rescores"] += 1
            c["score_seqs"] += Q * cfg["candG"] + (len(probe) * cfg["probeG"] if need else 0)
            np.savez_compressed(os.path.join(out, f"scores_step{step}.npz"), score=s, selected=sel,
                                **{a: b for a, b in sc.items()})
            C.log_jsonl(mpath, dict(step=step, rescore=True, gen_s=tm.t.get("gen", 0), bwd_s=tm.t.get("bwd", 0),
                                    pool_p=float(sc["p"].mean()), zero_signal=float(np.mean(sc["learn"] == 0)),
                                    sel_gsm=float(np.mean([pool[i]["source"] == "gsm8k" for i in sel])),
                                    sel_p=float(sc["p"][sel].mean()), in_band=int(inband.sum()),
                                    **{a: b for a, b in cons.items() if a not in ("step", "k")}))
            from collections import Counter
            mix = Counter(pool[i]["source"] for i in sel)
            mix = ", ".join(f"{k} {v / len(sel):.2f}" for k, v in mix.most_common())
            print(f"[{name}] step {step}: rescored in {sum(tm.t.values()):.0f}s; selected: {mix}", flush=True)
        # ---------- train ----------
        cand = state["selected"] if state["selected"] is not None else list(range(Q))
        idx = np.random.choice(cand, size=cfg["batch"], replace=len(cand) < cfg["batch"])
        t0 = time.time()
        st = rl.train_step(model, gen, opt, scaler, [pool[i] for i in idx], device, cfg)
        state["cost"]["train"] += time.time() - t0
        state["step"] += 1
        for i in idx:
            state["train_counts"][int(i)] += 1
        rec = dict(step=state["step"], **st, step_s=time.time() - t0, batch_idx=[int(i) for i in idx],
                   batch_gsm=float(np.mean([pool[i]["source"] == "gsm8k" for i in idx])))
        if cfg["eval_every"] and state["step"] % cfg["eval_every"] == 0 and state["step"] < cfg["steps"]:
            acc, _ = gsm8k_accuracy(gen, test, cfg["eval_max_new"]); rec["test_acc"] = acc
            state["evals"].append((state["step"], acc))
        C.log_jsonl(mpath, rec)
        if state["step"] % 5 == 0:
            print(f"[{name}] step {state['step']}/{cfg['steps']} reward {st['train_reward']:.3f} "
                  f"({rec['step_s']:.1f}s/step)", flush=True)
        if state["step"] == cfg["steps"] or (cfg["save_every"] and state["step"] % cfg["save_every"] == 0):
            _save_lora(os.path.join(out, f"lora_step{state['step']}.pt"), model)
        if state["step"] % cfg["ckpt_every"] == 0 or state["step"] == cfg["steps"]:
            C.save_ckpt(ck, model, opt, scaler, state)

    acc, correct = gsm8k_accuracy(gen, test, cfg["eval_max_new"])
    base = base_accuracy(gen, test, cfg, root)
    summ = dict(name=name, cell=name.rsplit("_s", 1)[0], seed=cfg["seed"], method=cfg["method"],
                depth=cfg["depth"], R=cfg["R"], candG=cfg["candG"], probeG=cfg["probeG"], top_frac=cfg["top_frac"],
                base_acc=base["acc"], final_acc=acc, gain=acc - base["acc"], n_test=len(test),
                cost=state["cost"], evals=state["evals"], backend=gen.backend,
                selection_consistency=[{a: b for a, b in c.items() if a != "selected"} for c in state["consist"]],
                train_counts=state["train_counts"],
                minutes_this_session=(time.time() - t_job) / 60)
    C.write_json(os.path.join(out, "test_correct.json"), correct)
    C.write_json(os.path.join(out, "summary.json"), summ)
    C.log_jsonl(mpath, dict(step=cfg["steps"], test_acc=acc))
    if os.path.exists(ck):
        os.remove(ck)
    print(f"[{name}] DONE  GSM8K test {base['acc']:.4f} -> {acc:.4f}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summ
