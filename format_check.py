"""Did training break the answer FORMAT on GSM8K (no \\boxed{}, letter answers, short replies)?

The evals save only 0/1 per question, so this regenerates the greedy GSM8K answers from the saved
LoRA snapshots (no training) and classifies every answer.

Usage
  python format_check.py --table_only [globs]      per-seed GSM8K accuracy from evals.jsonl (CPU, instant)
  python format_check.py [--steps final|all] [--slice I/N] [globs]     regenerate + classify (1 GPU)
  default glob: results_domains/mathfrac_node*

Per job and step (0 = base model): accuracy, share with \\boxed{}, share with no extractable answer
(unparseable), share whose final answer is a single letter A-H (multiple-choice habit), share that
mentions 'Options' or 'letter', share cut off at the token limit, answer length in tokens (mean,
median). Answers are written to <job>/format_check/step<N>.jsonl; the table to format_check.txt."""
import argparse
import glob
import json
import os
import re

import numpy as np


def jobs_in(pats):
    out = []
    for pat in pats:
        for top in sorted(glob.glob(pat)):
            for d in sorted(glob.glob(os.path.join(top, "*", "config.json"))):
                d = os.path.dirname(d)
                cfg = json.load(open(os.path.join(d, "config.json")))
                if cfg.get("method") != "screen":
                    out.append((d, cfg))
    return out


def table_only(jobs):
    print(f"{'job':60s} per eval step: GSM8K accuracy %")
    for d, cfg in jobs:
        ev = [json.loads(l) for l in open(os.path.join(d, "evals.jsonl"))] if os.path.exists(os.path.join(d, "evals.jsonl")) else []
        done = os.path.exists(os.path.join(d, "summary.json"))
        print(f"{os.path.basename(d):60s} " + "  ".join(f"s{r['step']}:{100 * r['gsm8k']:.1f}" for r in ev)
              + ("" if done else "  (running)"))


def classify(text, ntok, max_new, answer):
    from p6.data import last_boxed
    from p6.gen import extract_answer, reward
    b = last_boxed(text)
    ex = extract_answer(text)
    letter = bool(re.fullmatch(r"\s*\(?[A-H]\)?\s*\.?\s*", b)) if b is not None else bool(
        re.search(r"answer is:?\s*\(?[A-H]\)?\s*\.?\s*$", text.strip()))
    return dict(correct=reward(text, answer), boxed=b is not None, unparseable=ex is None, letter=letter,
                mc_words=bool(re.search(r"\bOptions\b|\bletter\b", text)), trunc=ntok >= max_new, ntok=ntok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("globs", nargs="*", default=["results_domains/mathfrac_node*"])
    ap.add_argument("--table_only", action="store_true")
    ap.add_argument("--steps", default="final", help="final (base + last) or all (base + every lora_step*.pt)")
    ap.add_argument("--slice", default="0/1", help="I/N: this GPU takes job k if k %% N == I")
    a = ap.parse_args()
    jobs = jobs_in(a.globs)
    if a.table_only:
        return table_only(jobs)
    node, n = map(int, a.slice.split("/"))
    jobs = [j for k, j in enumerate(jobs) if k % n == node]
    import torch
    from p6 import common as C
    from p6.data import gsm8k
    from p6.gen import get_generator, rl_prompt_ids
    device = C.get_device()
    cfg0 = jobs[0][1]
    model, tok = C.load_model(cfg0["model"], 0, device, cfg0["lora_r"], cfg0["lora_alpha"])
    if cfg0.get("data") == "synthetic":
        from p6.data import _synthetic_rl
        test = _synthetic_rl(cfg0.get("test_size") or 64, 3, "gsm8k")
    else:
        test = gsm8k("test")
    if cfg0.get("test_size"):
        test = test[:cfg0["test_size"]]
    ids = [rl_prompt_ids(tok, x["question"], cfg0["max_prompt"]) for x in test]
    max_new = cfg0["eval_max_new"]
    gen = get_generator(model, tok, device, "auto", jobs[0][0], cfg0["gen_batch"], cfg0["vllm_mem"],
                        max_model_len=cfg0["max_prompt"] + max_new + 8, seed=0)
    named = dict(model.named_parameters())
    rows, cache = [], {}

    def run_step(d, step, path):
        with torch.no_grad():
            if path is None:                                   # base model: LoRA off
                for nme, p in named.items():
                    if "lora_" in nme:
                        p.zero_()
            else:
                for nme, v in torch.load(path, map_location="cpu").items():
                    named[nme].copy_(v.to(named[nme].device))
        gen.work_dir = d
        gen.weights_changed()
        comps = gen.generate(ids, 1, max_new, greedy=True)
        recs = []
        for x, c in zip(test, comps):
            txt = gen.decode(c[0])
            recs.append(dict(classify(txt, len(c[0]), max_new, x["answer"]), text=txt))
        return recs

    for d, cfg in jobs:
        snaps = {int(re.findall(r"(\d+)", os.path.basename(f))[0]): f for f in glob.glob(os.path.join(d, "lora_step*.pt"))}
        if not snaps:
            continue
        steps = [0] + (sorted(snaps) if a.steps == "all" else [max(snaps)])
        os.makedirs(os.path.join(d, "format_check"), exist_ok=True)
        for s in steps:
            outp = os.path.join(d, "format_check", f"step{s}.jsonl")
            if os.path.exists(outp):
                recs = [json.loads(l) for l in open(outp)]
            elif s == 0 and "base" in cache:
                recs = cache["base"]
            else:
                recs = run_step(d, s, snaps.get(s))
                if s == 0:
                    cache["base"] = recs
            if not os.path.exists(outp):
                with open(outp, "w") as f:
                    for r in recs:
                        f.write(json.dumps(r) + "\n")
            m = lambda k: float(np.mean([r[k] for r in recs]))
            row = dict(job=os.path.basename(d), step=s, acc=m("correct"), boxed=m("boxed"), unparseable=m("unparseable"),
                       letter=m("letter"), mc_words=m("mc_words"), trunc=m("trunc"), mean_tok=m("ntok"),
                       median_tok=float(np.median([r["ntok"] for r in recs])))
            rows.append(row)
            print(f"{row['job']:58s} step {s:3d}  acc {100 * row['acc']:5.1f}  boxed {100 * row['boxed']:5.1f}  "
                  f"unparseable {100 * row['unparseable']:5.1f}  letter {100 * row['letter']:5.1f}  "
                  f"MC words {100 * row['mc_words']:5.1f}  cut off {100 * row['trunc']:5.1f}  "
                  f"tokens mean {row['mean_tok']:5.0f} median {row['median_tok']:4.0f}", flush=True)
    out = f"format_check_{node}of{n}.txt" if n > 1 else "format_check.txt"
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
