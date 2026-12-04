"""Datasets. Everything used for training or scoring comes from TRAIN splits; the
GSM8K TEST split (all 1,319 questions, original order) is used only for evaluation.

Item formats
  RLVR item: {"question", "answer" (number as string), "source"}
  SFT item : {"prompt", "response", "source"} (+ "answer" for GSM8K items)
"""
import random
import re

ALPACA_TMPL = "### Instruction:\n{instruction}\n\n### Response:\n"
MATH_SUBJECTS = ["algebra", "prealgebra", "number_theory", "counting_and_probability"]


def _norm(q):
    return " ".join(str(q).lower().split())


def gsm8k(split):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split=split)
    return [{"question": r["question"], "solution": r["answer"],
             "answer": r["answer"].split("####")[-1].strip().replace(",", ""), "source": "gsm8k"} for r in ds]


def last_boxed(text):
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    d = 0
    for k in range(j, len(text)):
        d += (text[k] == "{") - (text[k] == "}")
        if d == 0:
            return text[j + 1:k]
    return None


def _math_rows():
    from datasets import load_dataset
    try:
        rows = []
        for s in MATH_SUBJECTS:
            rows += [dict(r, type=s) for r in load_dataset("EleutherAI/hendrycks_math", s, split="train")]
        return rows
    except Exception as e:                             # noqa: BLE001
        print("EleutherAI/hendrycks_math failed:", e)
    for name in ["nlile/hendrycks-MATH-benchmark", "qwedsacf/competition_math"]:
        try:
            ds = load_dataset(name, split="train")
            nm = lambda t: str(t).lower().replace("&", "and").replace(" ", "_")
            return [dict(r, type=nm(r.get("type", r.get("subject", "")))) for r in ds
                    if nm(r.get("type", r.get("subject", ""))) in MATH_SUBJECTS]
        except Exception as e:                         # noqa: BLE001
            print(name, "failed:", e)
    return []


def math_numeric(max_level):
    """MATH train problems (level <= max_level) whose answer is a plain number."""
    out = []
    for r in _math_rows():
        lv = re.findall(r"\d", str(r.get("level", "Level 9")))
        if not lv or int(lv[0]) > max_level:
            continue
        ans = (r.get("answer") or last_boxed(r.get("solution", "")) or "")
        ans = ans.replace("\\!", "").replace(",", "").replace("$", "").strip()
        if re.fullmatch(r"-?\d+(\.\d+)?", ans):
            out.append({"question": r["problem"], "answer": ans, "source": f"math_{r.get('type', '')}", "level": int(lv[0])})
    return out


def alpaca():
    from datasets import load_dataset
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    out = []
    for r in ds:
        if not r["output"].strip():
            continue
        instr = r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "")
        out.append({"prompt": ALPACA_TMPL.format(instruction=instr), "response": r["output"], "source": "alpaca"})
    return out


def gsm_to_sft(x):
    return {"prompt": ALPACA_TMPL.format(instruction=x["question"]), "response": x["solution"],
            "answer": x["answer"], "question": x["question"], "source": "gsm8k"}


# ---------------- offline data for smoke tests ----------------
def _synthetic_rl(n, seed, kind):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(0, 4), rng.randint(0, 4)
        if kind == "gsm8k" or rng.random() < 0.5:
            out.append({"question": f"What is {a} + {b}?", "answer": str(a + b), "source": "gsm8k"})
        else:
            out.append({"question": f"Name the digit after {a}.", "answer": str(a + 1), "source": "other"})
    return out


def _synthetic_sft(n, seed, kind):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(2, 30), rng.randint(2, 30)
        if kind == "gsm8k" or rng.random() < 0.2:
            q = f"Tom has {a} apples and buys {b} more. How many apples does he have?"
            out.append({"prompt": ALPACA_TMPL.format(instruction=q), "question": q,
                        "response": f"He has {a} + {b} = {a + b} apples.\n#### {a + b}", "answer": str(a + b),
                        "source": "gsm8k"})
        else:
            w = rng.choice(["cat", "river", "music", "garden"])
            out.append({"prompt": ALPACA_TMPL.format(instruction=f"Write about a {w}."),
                        "response": f"The {w} was calm.", "source": "alpaca"})
    return out


# ---------------- experiment sets ----------------
def check_no_overlap(train_like, test, key="question"):
    tr = {_norm(x[key]) for x in train_like if key in x}
    te = {_norm(x[key]) for x in test}
    both = tr & te
    assert not both, f"{len(both)} training/probe questions also appear in the GSM8K test set"
    print(f"overlap check passed: 0 of {len(tr)} train/probe questions are in the {len(te)}-question test set")


def rl_sets(cfg):
    """probe (GSM8K train), pool (GSM8K train not in probe + MATH train), test (full GSM8K test)."""
    if cfg["data"] == "synthetic":
        return (_synthetic_rl(cfg["probe_size"], 1, "gsm8k"), _synthetic_rl(cfg["pool_size"], 2, "mix"),
                _synthetic_rl(cfg.get("test_size") or 64, 3, "gsm8k"))
    rng = random.Random(cfg["data_seed"])
    tr = gsm8k("train"); rng.shuffle(tr)
    probe = tr[:cfg["probe_size"]]
    n_g = int(round(cfg["pool_size"] * cfg["pool_gsm_frac"]))
    pool = tr[cfg["probe_size"]:cfg["probe_size"] + n_g]
    if n_g < cfg["pool_size"]:
        m = math_numeric(cfg["math_max_level"])
        if not m:
            print("WARNING: MATH could not be loaded; filling the pool with GSM8K train instead")
            m = tr[cfg["probe_size"] + n_g:]
        rng.shuffle(m)
        pool += m[:cfg["pool_size"] - n_g]
    rng.shuffle(pool)
    test = gsm8k("test")
    if cfg.get("test_size"):
        test = test[:cfg["test_size"]]
    check_no_overlap(probe + [p for p in pool if p["source"] == "gsm8k"], test)
    return probe, pool, test


def sft_sets(cfg):
    """probe (GSM8K train with worked solutions), pool (Alpaca + a few GSM8K train solutions), test."""
    if cfg["data"] == "synthetic":
        test = [{"question": x["question"], "answer": x["answer"], "prompt": x["prompt"]}
                for x in _synthetic_sft(cfg.get("test_size") or 64, 3, "gsm8k")]
        return _synthetic_sft(cfg["probe_size"], 1, "gsm8k"), _synthetic_sft(cfg["pool_size"], 2, "mix"), test
    rng = random.Random(cfg["data_seed"])
    tr = gsm8k("train"); rng.shuffle(tr)
    probe = [gsm_to_sft(x) for x in tr[:cfg["probe_size"]]]
    n_g = int(round(cfg["pool_size"] * cfg["pool_gsm_frac"]))
    al = alpaca(); rng.shuffle(al)
    pool = [gsm_to_sft(x) for x in tr[cfg["probe_size"]:cfg["probe_size"] + n_g]] + al[:cfg["pool_size"] - n_g]
    rng.shuffle(pool)
    test = gsm8k("test")
    if cfg.get("test_size"):
        test = test[:cfg["test_size"]]
    test = [dict(x, prompt=ALPACA_TMPL.format(instruction=x["question"])) for x in test]
    check_no_overlap(probe + [p for p in pool if p["source"] == "gsm8k"], test)
    return probe, pool, test


def looks_mathy(ex):
    t = ex.get("prompt", ex.get("question", "")) + ex.get("response", "")
    return bool(re.search(r"\d+\s*[-+*/x×]\s*\d+|\bcalculate\b|\bhow many\b|\bsolve\b|\bequation\b", t, re.I))
