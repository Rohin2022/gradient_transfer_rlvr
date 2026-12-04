"""Re-score finished jobs on the FULL GSM8K test set (1,319 questions) without retraining.
Each finished job folder holds its final LoRA adapter in vllm_adapter/ (written by the final eval).
Usage: python evalfull.py [--slice NODE_ID/N_NODES] [folder globs ...]   (default: results/*)
Writes summary_full.json and test_correct_full.json beside each job's summary.json."""
import glob
import json
import os
import sys

import numpy as np


def main():
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    from transformers import AutoTokenizer
    from p6.data import gsm8k, ALPACA_TMPL
    from p6.gen import reward, SYSTEM, SFT_STOPS

    args = sys.argv[1:]
    node, n_nodes = 0, 1
    if "--slice" in args:                           # --slice NODE_ID/N_NODES: this machine takes job i if i % N == NODE_ID
        i = args.index("--slice")
        node, n_nodes = map(int, args[i + 1].split("/"))
        args = args[:i] + args[i + 2:]
    pats = args or ["results/*"]
    files = sorted(f for p in pats for f in glob.glob(os.path.join(p, "*", "summary.json")))
    files = [f for k, f in enumerate(files) if k % n_nodes == node]
    todo = {}
    for f in files:
        if True:
            d = os.path.dirname(f)
            if os.path.exists(os.path.join(d, "summary_full.json")) or not os.path.isdir(os.path.join(d, "vllm_adapter")) \
                    or not os.path.exists(os.path.join(d, "config.json")):     # e.g. the reliability job (no training)
                continue
            cfg = json.load(open(os.path.join(d, "config.json")))
            todo.setdefault(cfg["model"], []).append((d, cfg))
    test = gsm8k("test")
    print(f"{sum(len(v) for v in todo.values())} jobs to re-score on {len(test)} questions", flush=True)
    for model, jobs in todo.items():
        sft = "max_len" in jobs[0][1]                       # SFT configs have max_len, RLVR ones do not
        tok = AutoTokenizer.from_pretrained(model)
        if sft:
            prompts = [ALPACA_TMPL.format(instruction=x["question"]) for x in test]
        else:
            prompts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                                {"role": "user", "content": x["question"]}],
                                               add_generation_prompt=True, tokenize=False) for x in test]
        llm = LLM(model=model, enable_lora=True, max_lora_rank=8, max_loras=1, gpu_memory_utilization=0.6,
                  dtype="bfloat16", max_model_len=2048, generation_config="vllm")

        def score(cfg, lora=None):
            sp = SamplingParams(temperature=0.0, max_tokens=cfg.get("eval_max_new", 512), repetition_penalty=1.0,
                                stop=SFT_STOPS if sft else None)
            outs = llm.generate(prompts, sp, lora_request=lora, use_tqdm=False)
            return [int(reward(o.outputs[0].text, x["answer"])) for o, x in zip(outs, test)]

        emn = jobs[0][1].get("eval_max_new", 512)
        bpath = os.path.join("results", f"base_full_{model.replace('/', '_')}_{emn}.json")
        if os.path.exists(bpath):
            base = json.load(open(bpath))
        else:
            c = score(jobs[0][1])
            base = dict(acc=float(np.mean(c)), correct=c)
            json.dump(base, open(bpath, "w"))
        print(f"{model}: base full-test accuracy {base['acc']:.4f}", flush=True)
        for k, (d, cfg) in enumerate(jobs):
            c = score(cfg, LoRARequest(f"job{k}", k + 1, os.path.abspath(os.path.join(d, "vllm_adapter"))))
            acc = float(np.mean(c))
            json.dump(c, open(os.path.join(d, "test_correct_full.json"), "w"))
            json.dump(dict(full_acc=acc, base_full_acc=base["acc"], full_gain=acc - base["acc"], n_full=len(test)),
                      open(os.path.join(d, "summary_full.json"), "w"))
            print(f"{os.path.basename(d)}: {base['acc']:.4f} -> {acc:.4f}", flush=True)
        del llm


if __name__ == "__main__":
    main()
