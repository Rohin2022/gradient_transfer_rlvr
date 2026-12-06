"""One RLVR selection job on a mixed-domain (or MATH-only) pool, with thorough logging.

Methods: random | learn (p(1-p)) | grad (cos, dot, or noise-aware 'eb' / 'jk', see scoring.py).
An equal-compute random arm is method=random with more steps and evaluations at the steps
where its answer budget equals each selection arm's budget (cfg['eval_at']).

Files in each job folder (everything needed to build plots later without rerunning):
  config.json, pool.json, probe.json          the exact data (index -> question, domain, answer)
  metrics.jsonl     one line per training step (reward, batch indices and domains, per-answer
                    rewards and lengths, grad norm, cumulative compute) and per rescore
  evals.jsonl       GSM8K test accuracy + held-out accuracy per domain at step 0, every
                    eval_every steps, at eval_at steps and at the end, with cumulative compute
  eval_correct/step{N}.json   per-question 0/1 for every eval set (paired tests)
  selection.jsonl   per rescore: selected indices and their p, per-domain shares of the selection
                    and of the pool, per-domain score/p/length/truncation stats, consistency with
                    the previous selection (overlap, Jaccard, Spearman), probe stats, what the
                    other scoring rules would have picked, noise-aware prior fit
  judge.jsonl       per rescore (grad arms): split-half selection quality of every scoring rule,
                    split-half reliabilities (candidate-only and with independent probe halves)
  scores_step{N}.npz   all per-candidate arrays: rewards and lengths per answer, per-answer
                    projections on the probe and its two halves (t), per-answer Gram matrices,
                    dot / norm / cos / noise-aware / jackknife scores, gradient sketch
  probe_step{N}.pt  the two probe-half gradients (gT_new = weighted mean of them)
  ckpt_before_rescore_step{N}.pt, lora_step{N}.pt, summary.json, test_correct.json
"""
import json
import math
import os
import time

import numpy as np
import torch

from . import common as C
from . import domains as DOM
from . import rl_mixed as RM
from . import scoring as SC
from .gen import get_generator, rl_prompt_ids
from .rl import CountSketch
from .run_rlvr import RL_DEFAULTS, _cos, _spearman, _save_lora

MIX_DEFAULTS = dict(RL_DEFAULTS)
MIX_DEFAULTS.update(
    setup="mixed", mix=dict(DOM.DEFAULT_MIX), domain_eval_size=150, probe_size=512, pool_gsm_frac=0.0,
    eval_every=15, eval_at=[], noise_aware="", na_d0=None, judge=True, judge_fracs=[0.05, 0.15],
    rescore_ckpt=True, save_every=10, smoke_reward=False, tag="",
    needle="math",          # domain whose share / AUC is tracked as "the relevant data" (math, gsm8k or countdown)
    target="gsm8k",         # probe + main test task: gsm8k, or countdown (GradAlign scenario 2)
    corrupt=0.0,            # share of pool items with coin-flip rewards (GradAlign scenario 1)
    temperature=1.0, top_p=1.0,   # sampling for all non-greedy answers (GradAlign: 0.7 / 0.95)
    loss_agg="sum",         # 'sum' = log-prob summed over tokens; 'tok' = per-token mean per answer (GradAlign-like)
)


def positives(pool, cfg):
    """The 'relevant' items whose share / AUC we track: clean items when part of the pool is corrupt,
    otherwise the needle domain. Returns (bool array, label)."""
    corrupt = np.array([bool(x.get("corrupt")) for x in pool])
    if corrupt.any():
        return ~corrupt, "clean"
    return np.array([x["domain"] == cfg["needle"] for x in pool]), cfg["needle"]


def job_name(cfg):
    m = cfg["method"]
    if m == "grad":
        sc = f"na{cfg['noise_aware']}" if cfg["noise_aware"] else cfg["score"]
        s = f"grad_{sc}_P{cfg['probe_size']}x{cfg['probeG']}_R{cfg['R']}_cG{cfg['candG']}_top{cfg['top_frac']}"
        if cfg["probe_ema"]:
            s += f"_ema{cfg['probe_ema']}"
        if cfg["depth"] is not None:
            s += f"_d{cfg['depth']}"
    elif m == "learn":
        s = f"learn_R{cfg['R']}_cG{cfg['candG']}_top{cfg['top_frac']}"
    elif m == "screen":
        s = f"screen_P{cfg['probe_size']}x{cfg['probeG']}_cG{cfg['candG']}"
    else:
        s = "random" if not cfg.get("eqc") else f"random_eqc{cfg['steps']}"
    return s + (f"_{cfg['tag']}" if cfg.get("tag") else "") + f"_s{cfg['seed']}"


def planned_answers(cfg, pool_size=None):
    """Answers generated for training + selection (evaluation excluded)."""
    Q = pool_size or cfg["pool_size"]
    n_res = 0 if cfg["method"] == "random" else math.ceil(cfg["steps"] / cfg["R"])
    per = Q * cfg["candG"] + (cfg["probe_size"] * cfg["probeG"] if cfg["method"] == "grad" else 0)
    return cfg["steps"] * cfg["batch"] * cfg["G"] + n_res * per


def _domain_stats(vals, dom, doms):
    vals = np.asarray(vals, float)
    return {d: float(np.mean(vals[dom == d])) if np.any(dom == d) else None for d in doms}


def _quantiles(vals, dom, doms):
    vals = np.asarray(vals, float)
    return {d: [float(x) for x in np.quantile(vals[dom == d], [0.05, 0.25, 0.5, 0.75, 0.95])] if np.any(dom == d)
            else None for d in doms}


def base_eval(gen, sets, cfg, root):
    key = (f"base_eval_{cfg['model'].replace('/', '_')}_{cfg['setup']}_{len(sets['gsm8k_test'])}_"
           f"{cfg['domain_eval_size']}_{cfg['eval_max_new']}"
           + ("" if cfg.get("target", "gsm8k") == "gsm8k" else f"_{cfg['target']}") + ".json")
    path = os.path.join(root, key)
    if os.path.exists(path):
        return json.load(open(path))
    res = RM.evaluate(gen, sets, cfg["eval_max_new"], smoke=cfg["smoke_reward"])
    out = {n: dict(acc=a, correct=c) for n, (a, c) in res.items()}
    C.write_json(path, out)
    return out


def _trim_logs(out, s):
    """After resuming from the checkpoint at step s, drop log lines written after it (they are redone),
    so every step appears once."""
    rules = {"selection.jsonl": lambda r: r.get("step", 0) < s, "judge.jsonl": lambda r: r.get("step", 0) < s,
             "evals.jsonl": lambda r: r.get("step", 0) <= s,
             "metrics.jsonl": lambda r: r.get("step", 0) < s if r.get("rescore") else r.get("step", 0) <= s}
    for f, keep in rules.items():
        p = os.path.join(out, f)
        if os.path.exists(p):
            recs = [r for r in C.read_jsonl(p) if keep(r)]
            tmp = p + ".tmp"
            with open(tmp, "w") as fh:
                for r in recs:
                    fh.write(json.dumps(r, default=float) + "\n")
            os.replace(tmp, p)


def run(cfg_over, root):
    if cfg_over.get("method") == "screen":
        return screen(cfg_over, root)
    cfg = dict(MIX_DEFAULTS); cfg.update(cfg_over)
    name = job_name(cfg)
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "summary.json")):
        print("already done:", name); return json.load(open(os.path.join(out, "summary.json")))
    C.write_json(os.path.join(out, "config.json"), cfg)
    device = C.get_device()
    C.seed_all(cfg["seed"])
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, test, evals = DOM.build_sets(cfg)
    sets = dict(gsm8k_test=test, **{f"{d}_eval": v for d, v in evals.items()})
    for x in probe + pool + [y for v in sets.values() for y in v]:
        x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
    keep = ("domain", "source", "question", "answer", "corrupt")
    for fname, items in (("pool.json", pool), ("probe.json", probe)):
        if not os.path.exists(os.path.join(out, fname)):
            C.write_json(os.path.join(out, fname), [dict(i=i, prompt_tokens=len(x["ids"]), **{k: x.get(k, "") for k in keep})
                                                    for i, x in enumerate(items)])
    if not os.path.exists(os.path.join(root, "eval_sets.json")):
        C.write_json(os.path.join(root, "eval_sets.json"), {n: [{k: x.get(k, "") for k in keep} for x in v]
                                                            for n, v in sets.items()})
    dom = np.array([x["domain"] for x in pool])
    doms = sorted(set(dom.tolist()))
    pool_frac = {d: float(np.mean(dom == d)) for d in doms}
    pos, pos_label = positives(pool, cfg)
    corrupt = np.array([bool(x.get("corrupt")) for x in pool])
    gen = get_generator(model, tok, device, cfg["backend"], out, cfg["gen_batch"], cfg["vllm_mem"],
                        max_model_len=cfg["max_prompt"] + max(cfg["max_new"], cfg["eval_max_new"]) + 8, seed=cfg["seed"],
                        temperature=cfg["temperature"], top_p=cfg["top_p"])
    params = C.trainable_lora(model)
    n_base = sum(p.numel() for n, p in model.named_parameters() if "lora_" not in n)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)
    scaler = C.make_scaler(device)
    ck = os.path.join(out, "ckpt.pt")
    mpath = os.path.join(out, "metrics.jsonl")
    epath = os.path.join(out, "evals.jsonl")
    os.makedirs(os.path.join(out, "eval_correct"), exist_ok=True)
    state = C.load_ckpt(ck, model, opt, scaler)
    Q = len(pool)
    k = max(cfg["batch"], int(round(cfg["top_frac"] * Q)))
    budget = planned_answers(cfg, Q)

    def do_eval(step, base=None):
        t0 = time.time()
        res = base if base is not None else {n: dict(acc=a, correct=c) for n, (a, c) in
                                             RM.evaluate(gen, sets, cfg["eval_max_new"], state["compute"],
                                                         cfg["smoke_reward"]).items()}
        C.write_json(os.path.join(out, "eval_correct", f"step{step}.json"), {n: v["correct"] for n, v in res.items()})
        rec = dict(step=step, gsm8k=res["gsm8k_test"]["acc"], target=cfg["target"],
                   dom={n[:-5]: v["acc"] for n, v in res.items() if n.endswith("_eval")},
                   cum=RM.totals(state["compute"], n_base), wall_min=state["wall_s"] / 60, eval_s=time.time() - t0,
                   note="base model" if base is not None else "")
        C.log_jsonl(epath, rec)
        state["evals"].append(dict(step=step, gsm8k=rec["gsm8k"], dom=rec["dom"], answers=rec["cum"]["answers"]))
        print(f"[{name}] eval step {step}: {cfg['target']} test {rec['gsm8k']:.4f} | " +
              " ".join(f"{d} {v:.3f}" for d, v in rec["dom"].items()), flush=True)
        return res

    if state is None:
        state = dict(step=0, selected=None, gT=None, compute=RM.new_compute(), evals=[], last_score=-10**9,
                     consist=[], prev_score=None, prev_gT_new=None, train_counts=[0] * Q, wall_s=0.0)
        base = base_eval(gen, sets, cfg, root)
        state["base"] = {n: v["acc"] for n, v in base.items()}
        do_eval(0, base)
        print(f"[{name}] pool {Q} ({', '.join(f'{d} {v:.2f}' for d, v in pool_frac.items())}), probe {len(probe)}, "
              f"planned answers {budget}", flush=True)
    else:
        print(f"[{name}] resuming at step {state['step']}", flush=True)
        _trim_logs(out, state["step"])
        gen.weights_changed()
    eval_steps = set(range(cfg["eval_every"], cfg["steps"], cfg["eval_every"])) if cfg["eval_every"] else set()
    eval_steps |= {int(s) for s in cfg["eval_at"] if 0 < int(s) < cfg["steps"]}
    sketch = None
    m = cfg["method"]
    t_job = time.time()

    while state["step"] < cfg["steps"]:
        t_loop = time.time()
        step = state["step"]
        rescore = m in ("learn", "grad") and step - state["last_score"] >= cfg["R"]
        if rescore:
            if cfg["rescore_ckpt"]:
                C.save_ckpt(os.path.join(out, f"ckpt_before_rescore_step{step}.pt"), model, opt, scaler, state)
            tm = C.Timer(device)
            comp = state["compute"]
            need = m == "grad"
            pinfo, dirs, norms = {}, None, None
            if need:
                gT_new, h1, h2, probe_p, pinfo = RM.probe_gradient(model, gen, probe, cfg["probeG"], cfg["depth"],
                                                                   device, cfg, tm, comp)
                if state["gT"] is not None and cfg["probe_ema"]:
                    gT = cfg["probe_ema"] * state["gT"].to(device) + (1 - cfg["probe_ema"]) * gT_new
                else:
                    gT = gT_new
                if cfg["sketch_dim"] and sketch is None:
                    sketch = CountSketch(gT_new.numel(), cfg["sketch_dim"], device)
                rho = pinfo["probe_half_cos"]
                pinfo.update(probe_rel_full_sb=2 * rho / (1 + rho) if rho > -1 else None,
                             probe_cos_prev_raw=_cos(gT_new.cpu(), state["prev_gT_new"]) if state["prev_gT_new"] is not None else None,
                             probe_cos_prev_ema=_cos(gT.cpu(), state["gT"]) if state["gT"] is not None else None,
                             gT_norm=float(gT.norm()), gT_new_norm=float(gT_new.norm()))
                torch.save(dict(step=step, h1=h1.detach().half().cpu(), h2=h2.detach().half().cpu(),
                                probe_p=probe_p, ema=cfg["probe_ema"], **pinfo),
                           os.path.join(out, f"probe_step{step}.pt"))
                state["prev_gT_new"] = gT_new.detach().cpu()
                state["gT"] = gT.detach().cpu()
                dirs = [gT, h1, h2]
                norms = [float(v.norm()) for v in dirs]
            sc = RM.score_pool(model, gen, pool, dirs, cfg["candG"], cfg["depth"], device, cfg, tm, comp,
                               need_grad=need, sketch=sketch)
            r = sc["r"].astype(float)
            G = r.shape[1]
            if need:
                st = SC.candidate_stats(r, sc["t"][:, :, 0], sc["gram"], norms[0], d0=cfg["na_d0"])
                err = float(np.max(np.abs(st["dot"] - sc["dot"])) / (np.max(np.abs(sc["dot"])) + 1e-30))
                if err > 1e-2:
                    print(f"[{name}] WARNING: per-answer dot differs from the summed-gradient dot (rel {err:.3g})", flush=True)
                st["dot_direct"] = sc["dot"]; st["dot_consistency_err"] = err
            else:
                kk_ = r.sum(1)
                a_, b_ = SC.betabin_fit(kk_, G)
                st = dict(k=kk_, p=kk_ / G, learn=(kk_ / G) * (1 - kk_ / G), lam_post=SC.lam_post(kk_, G, a_, b_))
            if m == "learn":
                s = st["learn"]
            elif cfg["noise_aware"]:
                s = st[{"eb": "na", "jk": "jk"}[cfg["noise_aware"]]]
            else:
                s = st[cfg["score"]]
            s = np.asarray(s, float)
            tie = np.random.random(Q)                           # global RNG: part of the checkpoint
            sel = np.lexsort((tie, -s))[:k]
            # ---- consistency and what other rules would pick
            prev_sel, prev_s = state["selected"], state["prev_score"]
            cons = dict(step=step, k=int(len(sel)))
            if prev_sel is not None:
                ov = len(set(sel.tolist()) & set(prev_sel))
                cons.update(overlap_prev=ov / len(sel), jaccard_prev=ov / len(set(sel.tolist()) | set(prev_sel)))
            if prev_s is not None:
                cons["spearman_prev"] = _spearman(s, np.asarray(prev_s))
            if state["consist"]:
                cons["overlap_first"] = len(set(sel.tolist()) & set(state["consist"][0]["selected"])) / len(sel)
            alt = {}
            for rule in ["learn", "cos", "dot", "na", "jk"]:
                if rule in st:
                    a_sel = np.lexsort((tie, -np.asarray(st[rule], float)))[:k]
                    alt[rule] = dict(overlap=len(set(a_sel.tolist()) & set(sel.tolist())) / k,
                                     dom={d: float(np.mean(dom[a_sel] == d)) for d in doms},
                                     p=float(st["p"][a_sel].mean()),
                                     auc_needle=SC.auc(st[rule], pos))
            p = st["p"]
            lens = sc["lens"].astype(float)
            rec = dict(cons, selected=sel.tolist(), selected_p=p[sel].tolist(),
                       sel_domain={d: float(np.mean(dom[sel] == d)) for d in doms}, pool_domain=pool_frac,
                       dom_p=_domain_stats(p, dom, doms), dom_zero_signal=_domain_stats((p == 0) | (p == 1), dom, doms),
                       dom_len=_domain_stats(lens.mean(1), dom, doms), dom_trunc=_domain_stats(sc["trunc"].mean(1), dom, doms),
                       dom_score_mean=_domain_stats(s, dom, doms), dom_score_q=_quantiles(s, dom, doms),
                       sel_p_mean=float(p[sel].mean()), auc_needle=SC.auc(s, pos), needle=pos_label,
                       sel_corrupt=float(corrupt[sel].mean()), pool_corrupt=float(corrupt.mean()), sel_zero_signal=float(np.mean((p[sel] == 0) | (p[sel] == 1))),
                       alt_rules=alt, **pinfo)
            if need:
                rec.update(na_fit=dict(mu_zeta=st["mu_zeta"], tau2_zeta=st["tau2_zeta"], shrink_mean=st["shrink_mean"],
                                       beta_a=st["beta_a"], beta_b=st["beta_b"], mu_dot_jk=st["mu_dot_jk"],
                                       tau2_dot_jk=st["tau2_dot_jk"]), dot_consistency_err=st["dot_consistency_err"])
            state["consist"].append(dict(cons, selected=sel.tolist()))
            C.log_jsonl(os.path.join(out, "selection.jsonl"), rec)
            if need and cfg["judge"] and G >= 4:
                jd = SC.judge(r, sc["t"], sc["gram"], norms, dom, tuple(cfg["judge_fracs"]), seed=1000 * cfg["seed"] + step)
                C.log_jsonl(os.path.join(out, "judge.jsonl"), dict(step=step, probe_half_cos=pinfo["probe_half_cos"],
                                                                     probe_rel_full_sb=pinfo["probe_rel_full_sb"], **jd))
                print(f"[{name}] judge (selection differential, top 15%, independent halves): " +
                      " ".join(f"{rl} {jd.get(f'ind_top0.15_{rl}', float('nan')):+.2f}" for rl in SC.RULES), flush=True)
            save = dict(score=s, selected=sel, domain=np.array([doms.index(d) for d in dom]), domains=np.array(doms),
                        r=sc["r"], lens=sc["lens"], trunc=sc["trunc"])
            for key in ("t", "gram", "dot", "norm", "sketch"):
                if key in sc:
                    save[key] = sc[key]
            for key, v in st.items():
                if isinstance(v, np.ndarray) and v.shape == (Q,):
                    save["st_" + key] = v
            np.savez_compressed(os.path.join(out, f"scores_step{step}.npz"), **save)
            state["prev_score"] = s.tolist()
            state["selected"] = sel.tolist(); state["last_score"] = step
            C.log_jsonl(mpath, dict(step=step, rescore=True, gen_s=tm.t.get("gen", 0), bwd_s=tm.t.get("bwd", 0),
                                    sel_p=float(p[sel].mean()), pool_p=float(p.mean()),
                                    sel_domain=rec["sel_domain"], cum=RM.totals(state["compute"], n_base),
                                    **{a: b for a, b in cons.items() if a not in ("step", "k")}))
            print(f"[{name}] step {step}: rescored in {sum(tm.t.values()):.0f}s; selected " +
                  ", ".join(f"{d} {v:.2f}" for d, v in rec["sel_domain"].items()) + f"; mean p {p[sel].mean():.2f}" +
                  (f"; corrupt {rec['sel_corrupt']:.2f} (pool {rec['pool_corrupt']:.2f})" if corrupt.any() else ""),
                  flush=True)
        # ---------- train ----------
        cand = state["selected"] if state["selected"] is not None else list(range(Q))
        idx = np.random.choice(cand, size=cfg["batch"], replace=len(cand) < cfg["batch"])
        t0 = time.time()
        stt = RM.train_step(model, gen, opt, scaler, [pool[i] for i in idx], device, cfg, state["compute"])
        state["step"] += 1
        for i in idx:
            state["train_counts"][int(i)] += 1
        bd = dom[idx]
        prw = np.array(stt["prompt_rewards"])
        rec = dict(step=state["step"], **stt, step_s=time.time() - t0, batch_idx=[int(i) for i in idx],
                   batch_domain={d: int(np.sum(bd == d)) for d in doms}, batch_corrupt=int(corrupt[idx].sum()),
                   batch_domain_reward={d: float(prw[bd == d].mean()) for d in doms if np.any(bd == d)})
        state["wall_s"] += time.time() - t_loop
        rec["cum"] = RM.totals(state["compute"], n_base)
        C.log_jsonl(mpath, rec)
        if state["step"] % 5 == 0:
            print(f"[{name}] step {state['step']}/{cfg['steps']} reward {stt['train_reward']:.3f} "
                  f"({rec['step_s']:.1f}s/step)", flush=True)
        if state["step"] in eval_steps:
            do_eval(state["step"])
        if state["step"] == cfg["steps"] or (cfg["save_every"] and state["step"] % cfg["save_every"] == 0) \
                or state["step"] in eval_steps:
            _save_lora(os.path.join(out, f"lora_step{state['step']}.pt"), model)
        if state["step"] % cfg["ckpt_every"] == 0 or state["step"] == cfg["steps"] or state["step"] in eval_steps:
            C.save_ckpt(ck, model, opt, scaler, state)

    res = do_eval(cfg["steps"])
    tot = RM.totals(state["compute"], n_base)
    summ = dict(name=name, cell=name.rsplit("_s", 1)[0], seed=cfg["seed"], setup=cfg["setup"], method=m,
                target=cfg["target"], corrupt=cfg["corrupt"], temperature=cfg["temperature"], top_p=cfg["top_p"],
                loss_agg=cfg["loss_agg"], model=cfg["model"],
                train_corrupt_share=float(np.dot(state["train_counts"], corrupt) / max(1, sum(state["train_counts"]))),
                score=cfg["score"], noise_aware=cfg["noise_aware"], probe_size=cfg["probe_size"], probeG=cfg["probeG"],
                candG=cfg["candG"], R=cfg["R"], top_frac=cfg["top_frac"], steps=cfg["steps"],
                base_acc=state["base"]["gsm8k_test"], final_acc=res["gsm8k_test"]["acc"],
                gain=res["gsm8k_test"]["acc"] - state["base"]["gsm8k_test"], n_test=len(test),
                domain_base={n[:-5]: v for n, v in state["base"].items() if n.endswith("_eval")},
                domain_final={n[:-5]: v["acc"] for n, v in res.items() if n.endswith("_eval")},
                planned_answers=budget, compute=tot, compute_by_category=state["compute"], evals=state["evals"],
                cost=dict(score_gen=state["compute"]["score_cand"]["gen_s"] + state["compute"]["score_probe"]["gen_s"],
                          score_bwd=state["compute"]["score_cand"]["bwd_s"] + state["compute"]["score_probe"]["bwd_s"],
                          train=state["compute"]["train"]["gen_s"] + state["compute"]["train"]["bwd_s"],
                          n_rescores=len(state["consist"])),
                selection_consistency=[{a: b for a, b in c.items() if a != "selected"} for c in state["consist"]],
                train_counts=state["train_counts"], backend=gen.backend, wall_min=state["wall_s"] / 60,
                minutes_this_session=(time.time() - t_job) / 60)
    C.write_json(os.path.join(out, "test_correct.json"), res["gsm8k_test"]["correct"])
    C.write_json(os.path.join(out, "summary.json"), summ)
    if os.path.exists(ck):
        os.remove(ck)
    print(f"[{name}] DONE  {cfg['target']} test {summ['base_acc']:.4f} -> {summ['final_acc']:.4f}  "
          f"(answers generated for training+selection: {tot['answers']})", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summ


# ---------------------------------------------------------------- no-training screen
def screen(cfg_over, root):
    """Score the pool ONCE with the base model, candG answers per candidate split in two halves.
    Per scoring rule: AUC for 'needle domain (cfg needle: math or gsm8k) vs the rest' (full answers and
    each half), ICC between the two halves (how much of the score is the prompt rather than the sampled
    answers), and the needle share of the top 5/15/30%. Writes screen.json and screen_scores.npz. No training."""
    cfg = dict(MIX_DEFAULTS); cfg.update(cfg_over)
    name = job_name(cfg)
    out = os.path.join(root, name)
    os.makedirs(out, exist_ok=True)
    if os.path.exists(os.path.join(out, "screen.json")):
        print("already done:", name); return json.load(open(os.path.join(out, "screen.json")))
    C.write_json(os.path.join(out, "config.json"), cfg)
    device = C.get_device()
    C.seed_all(cfg["seed"])
    model, tok = C.load_model(cfg["model"], cfg["seed"], device, cfg["lora_r"], cfg["lora_alpha"])
    probe, pool, _, _ = DOM.build_sets(dict(cfg, domain_eval_size=min(cfg["domain_eval_size"], 8)))
    for x in probe + pool:
        x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
    C.write_json(os.path.join(out, "pool.json"), [dict(i=i, domain=x["domain"], source=x.get("source", ""),
                                                       question=x["question"], answer=x["answer"], corrupt=bool(x.get("corrupt")))
                                                  for i, x in enumerate(pool)])
    gen = get_generator(model, tok, device, cfg["backend"], out, cfg["gen_batch"], cfg["vllm_mem"],
                        max_model_len=cfg["max_prompt"] + max(cfg["max_new"], cfg["eval_max_new"]) + 8, seed=cfg["seed"],
                        temperature=cfg["temperature"], top_p=cfg["top_p"])
    comp = RM.new_compute(); tm = C.Timer(device)
    gT, h1, h2, probe_p, pinfo = RM.probe_gradient(model, gen, probe, cfg["probeG"], cfg["depth"], device, cfg, tm, comp)
    dirs = [gT, h1, h2]; norms = [float(v.norm()) for v in dirs]
    sc = RM.score_pool(model, gen, pool, dirs, cfg["candG"], cfg["depth"], device, cfg, tm, comp, need_grad=True)
    dom = np.array([x["domain"] for x in pool]); is_m, pos_label = positives(pool, cfg)
    r = sc["r"].astype(float); G = r.shape[1]; h = G // 2
    full = SC.candidate_stats(r, sc["t"][:, :, 0], sc["gram"], norms[0])
    A = SC.candidate_stats(r[:, :h], sc["t"][:, :h, 0], sc["gram"][:, :h, :h], norms[0])
    B = SC.candidate_stats(r[:, h:], sc["t"][:, h:, 0], sc["gram"][:, h:, h:], norms[0])
    rules = [x for x in ["learn", "cos", "dot", "na", "jk"] if x in full]
    res = dict(name=name, mix=cfg["mix"], pool=len(pool), needle=pos_label, needle_share=float(is_m.mean()), candG=G,
               target=cfg["target"], corrupt=cfg["corrupt"], temperature=cfg["temperature"], top_p=cfg["top_p"],
               loss_agg=cfg["loss_agg"], model=cfg["model"], max_new=cfg["max_new"],
               trunc_by_domain={d: float(sc["trunc"][dom == d].mean()) for d in sorted(set(dom.tolist()))},
               len_by_domain={d: float(sc["lens"][dom == d].mean()) for d in sorted(set(dom.tolist()))}, **pinfo,
               probe_rel_full_sb=2 * pinfo["probe_half_cos"] / (1 + pinfo["probe_half_cos"]),
               p_by_domain={d: float(r[dom == d].mean()) for d in sorted(set(dom.tolist()))},
               zero_signal_by_domain={d: float(np.mean((full["p"][dom == d] == 0) | (full["p"][dom == d] == 1)))
                                      for d in sorted(set(dom.tolist()))}, rules={})
    rng = np.random.default_rng(0)
    for rl_ in rules:
        e = dict(auc_needle=SC.auc(full[rl_], is_m), auc_needle_halfA=SC.auc(A[rl_], is_m), auc_needle_halfB=SC.auc(B[rl_], is_m),
                 icc_halves=SC.icc_two(A[rl_], B[rl_]), spearman_halves=SC.spearman(A[rl_], B[rl_]))
        for f in (0.05, 0.15, 0.3):
            kk = max(1, int(round(f * len(pool))))
            e[f"needle_share_top{f}"] = float(is_m[SC.topk(full[rl_], kk, rng)].mean())
        res["rules"][rl_] = e
    # the same numbers with fewer answers per candidate (subsamples of this run): at level L the AUC uses
    # answers [0, L) and the ICC compares two independent sets [0, L) and [L, 2L); at L = G the ICC is the
    # Spearman-Brown step-up of the ICC at G/2
    res["by_G"] = {}
    L = G
    levels = []
    while L >= 4:
        levels.append(L); L //= 2
    stats_at = {}
    for L in sorted(levels):
        stats_at[L] = full if L == G else SC.candidate_stats(r[:, :L], sc["t"][:, :L, 0], sc["gram"][:, :L, :L], norms[0])
    for L in sorted(levels):
        row = {}
        for rl_ in rules:
            if 2 * L <= G:
                o = SC.candidate_stats(r[:, L:2 * L], sc["t"][:, L:2 * L, 0], sc["gram"][:, L:2 * L, L:2 * L], norms[0])
                icc = SC.icc_two(stats_at[L][rl_], o[rl_])
                rho = SC.spearman(stats_at[L][rl_], o[rl_])
            else:                                       # Spearman-Brown step-up (0 if the half value is <= 0)
                h_ = res["by_G"].get(str(L // 2), {}).get(rl_, {})
                up = lambda x: (2 * x / (1 + x) if x > 0 else 0.0) if x == x else float("nan")
                icc, rho = up(h_.get("icc", float("nan"))), up(h_.get("spearman", float("nan")))
            kk = max(1, int(round(0.15 * len(pool))))
            row[rl_] = dict(auc=SC.auc(stats_at[L][rl_], is_m), icc=icc, spearman=rho,
                            needle_share_top15=float(is_m[SC.topk(stats_at[L][rl_], kk, rng)].mean()))
        res["by_G"][str(L)] = row
    res["compute"] = RM.totals(comp); res["seconds"] = tm.t
    np.savez_compressed(os.path.join(out, "screen_scores.npz"), domain=dom, positive=is_m, r=sc["r"], lens=sc["lens"], t=sc["t"],
                        gram=sc["gram"], **{f"full_{k}": v for k, v in full.items() if isinstance(v, np.ndarray)})
    C.write_json(os.path.join(out, "screen.json"), res)
    print(f"[{name}] {pos_label} share {res['needle_share']:.2f}; AUC {pos_label} vs rest / ICC halves: " +
          "  ".join(f"{k} {v['auc_needle']:.2f}/{v['icc_halves']:.2f}" for k, v in res["rules"].items()), flush=True)
    for L, row in res["by_G"].items():
        print(f"[{name}]   {L:>2s} answers per candidate: AUC/ICC " +
              "  ".join(f"{k} {v['auc']:.2f}/{v['icc']:+.2f}" for k, v in row.items()), flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- offline eval curves for older runs
def evalcurve(job_dirs, setup="mixed", domain_eval_size=150, backend="auto"):
    """Evaluate every saved lora_step*.pt of finished or running jobs (e.g. the MATH-only runs from
    run_rlvr, which saved LoRA snapshots every 10 steps) on GSM8K test + the held-out domain sets.
    Writes evalcurve.jsonl (+ evalcurve_correct/step{N}.json) in each job folder; finished steps are skipped."""
    import glob as _g
    import re
    model = tok = gen = sets = None
    device = C.get_device()
    for d in job_dirs:
        cfgp = os.path.join(d, "config.json")
        snaps = sorted(_g.glob(os.path.join(d, "lora_step*.pt")), key=lambda f: int(re.findall(r"(\d+)", os.path.basename(f))[0]))
        if not os.path.exists(cfgp) or not snaps:
            continue
        cfg = dict(MIX_DEFAULTS); cfg.update(json.load(open(cfgp)))
        cfg.update(setup=setup, domain_eval_size=domain_eval_size)
        done = {r["step"] for r in C.read_jsonl(os.path.join(d, "evalcurve.jsonl"))}
        todo = [f for f in snaps if int(re.findall(r"(\d+)", os.path.basename(f))[0]) not in done]
        if not todo:
            continue
        if model is None:
            model, tok = C.load_model(cfg["model"], 0, device, cfg["lora_r"], cfg["lora_alpha"])
            _, _, test, evals = DOM.build_sets(dict(cfg, probe_size=min(cfg.get("probe_size", 64), DOM.PROBE_MAX),
                                                    pool_size=min(cfg.get("pool_size", 512), 512)))
            sets = dict(gsm8k_test=test, **{f"{k}_eval": v for k, v in evals.items()})
            for x in [y for v in sets.values() for y in v]:
                x["ids"] = rl_prompt_ids(tok, x["question"], cfg["max_prompt"])
            gen = get_generator(model, tok, device, backend, d, cfg["gen_batch"], cfg["vllm_mem"],
                                max_model_len=cfg["max_prompt"] + cfg["eval_max_new"] + 8, seed=0)
        os.makedirs(os.path.join(d, "evalcurve_correct"), exist_ok=True)
        gen.work_dir = d
        named = dict(model.named_parameters())
        for f in todo:
            step = int(re.findall(r"(\d+)", os.path.basename(f))[0])
            sd = torch.load(f, map_location="cpu")
            with torch.no_grad():
                for n, v in sd.items():
                    named[n].copy_(v.to(named[n].device))
            gen.weights_changed()
            res = RM.evaluate(gen, sets, cfg["eval_max_new"])
            C.write_json(os.path.join(d, "evalcurve_correct", f"step{step}.json"), {n: c for n, (a, c) in res.items()})
            C.log_jsonl(os.path.join(d, "evalcurve.jsonl"), dict(step=step, gsm8k=res["gsm8k_test"][0],
                                                                 dom={n[:-5]: a for n, (a, c) in res.items() if n.endswith("_eval")}))
            print(f"[evalcurve] {os.path.basename(d)} step {step}: GSM8K {res['gsm8k_test'][0]:.4f}", flush=True)
