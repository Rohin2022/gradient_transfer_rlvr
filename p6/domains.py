"""Mixed-domain prompt pools for RLVR selection, each with a verifiable 0/1 reward.

Domains (all answers are checked by code, no model judge)
  math      MATH train, numeric answers (in-domain for GSM8K, harder)
  svamp     SVAMP word problems (ChilleD/SVAMP), numeric answers (very close to GSM8K)
  countdown generated: reach a target with + - * / using each given number once (related arithmetic)
  knights   generated Knights-and-Knaves logic puzzles with a unique solution (reasoning, not arithmetic)
  arc       ARC-Easy + ARC-Challenge multiple choice science (allenai/ai2_arc), letter answer (unrelated)
  gsm8k     GSM8K train (only if given a weight; off by default)

The probe and the test set are GSM8K (train / test) by default; with cfg["target"] = "countdown"
both are freshly generated Countdown puzzles (GradAlign's scenario 2: probe, test and needle are
the same task), disjoint from each other, the pool and the held-out sets. cfg["corrupt"] = f marks a
fixed random share f of the pool "corrupt": those items get coin-flip rewards (rl_mixed.rewards_item;
GradAlign's scenario 1). Every pool item carries "domain" and "kind"
(num | countdown | knights | mc); `check(text, item)` is the reward.

Held-out evaluation sets per domain (`eval_sets`) are the same for every setup and
seed, and never overlap any pool: MATH items outside the MATH-only pool, SVAMP test,
ARC test, and freshly generated Countdown / Knights puzzles (deduplicated).
"""
import random
import re
from fractions import Fraction

from . import data as D
from .data import last_boxed

DOMAINS = ["math", "svamp", "countdown", "knights", "arc", "gsm8k"]
DEFAULT_MIX = dict(math=0.30, svamp=0.20, countdown=0.15, knights=0.15, arc=0.20)
PROBE_MAX = 512          # GSM8K train items reserved for probes (smaller probes are nested prefixes)
EVAL_SEED = 4242


# ======================================================================= checkers
def _cut(text):
    return re.split(r"\n?###\s*(?:Instruction|Response)", text)[0]


def _strip_tex(s):
    s = re.sub(r"\\text\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^{}]*)\}", r"\1", s)
    return s


# ---- numeric (math, svamp, gsm8k): the existing GSM8K/MATH reward
def check_num(text, item):
    from .gen import reward
    return reward(text, item["answer"])


# ---- countdown
_CD_ALLOWED = None


def _cd_normalize(s):
    s = _strip_tex(s)
    for a in ["\\left", "\\right", "$", "\\(", "\\)", "\\!", "\\,", "\\;", "\\ "]:
        s = s.replace(a, "")
    for _ in range(3):
        s = re.sub(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", s)
    s = re.sub(r"\\times|×|\\cdot|·|∗", "*", s)
    s = re.sub(r"\\div|÷|:", "/", s)
    s = re.sub(r"(?<=[\d)\]])\s*[xX]\s*(?=[\d(\[])", "*", s)
    s = s.replace("−", "-").replace("–", "-")
    s = s.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    return s.strip().rstrip(".").strip()


def _cd_eval(expr):
    """Exact value (Fraction) and the list of integer literals of an arithmetic expression,
    or (None, None) if it is not a plain + - * / expression over integers."""
    import ast
    try:
        tree = ast.parse(expr, mode="eval")
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return None, None
    nums = []

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            nums.append(n.value); return Fraction(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand); return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if b == 0:
                raise ZeroDivisionError
            return a / b
        raise ValueError("not allowed")
    try:
        if len(expr) > 200:
            return None, None
        return ev(tree), nums
    except (ValueError, ZeroDivisionError, RecursionError, TypeError):
        return None, None


def check_countdown(text, item):
    t = _cut(text)
    b = last_boxed(t)
    cands = [b] if b is not None else []
    if not cands:                                   # no box: last line that looks like an expression
        lines = [ln for ln in t.strip().splitlines() if re.search(r"\d\s*[-+*/×÷]\s*\(?\d", ln)]
        if lines:
            cands = [lines[-1]]
    target = Fraction(int(item["target"]))
    want = sorted(item["numbers"])
    for c in cands:
        s = _cd_normalize(c)
        for side in s.split("="):
            side = side.strip()
            if not side:
                continue
            v, nums = _cd_eval(side)
            if v is None:                           # e.g. "so 4 * (22 + 16)": longest expression-like run
                runs = re.findall(r"[\d\s+\-*/().]+", side)
                if runs:
                    v, nums = _cd_eval(max(runs, key=len).strip())
            if v is not None and sorted(nums) == want and v == target:
                return 1.0
    return 0.0


# ---- knights and knaves
_ROLE = re.compile(r"\b(knights?|knaves?)\b", re.I)


def check_knights(text, item):
    """Reward 1 if the set of knights read from the \\boxed{} answer equals the true set.
    Accepts '\\boxed{Alice, Carl}', '\\boxed{Alice is a knight, Ben is a knave}',
    '\\boxed{Knights: Alice; Knaves: Ben}', '\\boxed{none}'. Names not mentioned count as knaves."""
    b = last_boxed(_cut(text))
    if b is None:
        return 0.0
    s = _strip_tex(b)
    names = item["names"]
    pat = {n: re.compile(r"\b" + re.escape(n) + r"\b", re.I) for n in names}
    knights, knaves = set(), set()
    if not any(p.search(s) for p in pat.values()):
        return float(bool(re.search(r"\b(none|no one|nobody|no knights)\b", s, re.I)) and not item["knights"])
    for group in re.split(r"[;\n.]", s):
        first = min([m.start() for p in pat.values() for m in [p.search(group)] if m] or [len(group)])
        head = _ROLE.findall(group[:first])
        kinds = {w.lower().rstrip("s") for w in _ROLE.findall(group)}
        glabel = head[-1].lower().rstrip("s") if head else (kinds.pop() if len(kinds) == 1 else None)
        for seg in re.split(r",|\band\b|&", group):
            who = [n for n in names if pat[n].search(seg)]
            if not who:
                continue
            roles = _ROLE.findall(seg)
            lab = roles[-1].lower().rstrip("s") if roles else (glabel or "knight")
            (knights if lab == "knight" else knaves).update(who)
    if knights & knaves:
        return 0.0
    return float(knights == set(item["knights"]))


# ---- multiple choice
def check_mc(text, item):
    t = _cut(text)
    b = last_boxed(t)
    letter = None
    letters = item["letters"]
    if b is not None:
        s = _strip_tex(b).strip()
        m = re.match(r"^\(?([A-H])\)?(?:[\s.):]|$)", s)
        if m:
            letter = m.group(1)
        elif re.fullmatch(r"\(?[a-h]\)?", s):
            letter = s.strip("()").upper()
        else:
            norm = lambda z: re.sub(r"[^a-z0-9]", "", z.lower())
            hits = [L for L, o in zip(letters, item["options"]) if norm(o) and norm(o) == norm(s)]
            letter = hits[0] if len(hits) == 1 else None
    else:
        m = re.findall(r"answer is:?\s*\(?([A-H])\)?\b", t)
        letter = m[-1] if m else None
    return float(letter == item["answer"])


CHECKERS = dict(num=check_num, countdown=check_countdown, knights=check_knights, mc=check_mc)


def check(text, item):
    return CHECKERS[item.get("kind", "num")](text, item)


# ======================================================================= generators
def _cd_build(rng, nums):
    """Random expression tree over all numbers; returns (expr, value) with an integer value."""
    items = [(str(n), Fraction(n)) for n in nums]
    while len(items) > 1:
        i, j = rng.sample(range(len(items)), 2)
        (ea, va), (eb, vb) = items[i], items[j]
        ops = ["+", "*"] + (["-"] if va > vb else []) + (["/"] if vb != 0 and (va / vb).denominator == 1 and vb != 1 else [])
        op = rng.choice(ops)
        v = dict(zip("+-*/", [va + vb, va - vb, va * vb, va / vb if vb else None]))[op]
        new = (f"({ea} {op} {eb})", v)
        items = [x for k, x in enumerate(items) if k not in (i, j)] + [new]
    e, v = items[0]
    return e[1:-1] if e.startswith("(") else e, v


def countdown_items(n, seed, three_frac=0.7, exclude=()):
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    while len(out) < n:
        k = 3 if rng.random() < three_frac else 4
        nums = [rng.randint(1, 25) for _ in range(k)]
        expr, v = _cd_build(rng, nums)
        if v.denominator != 1 or not (2 <= v <= 250) or int(v) in nums:
            continue
        q = (f"Using the numbers {nums}, write an arithmetic expression that equals {int(v)}. "
             f"You may use +, -, *, / and parentheses, and you must use each number exactly once. "
             f"Put the final expression in \\boxed{{}}.")
        if q in seen:
            continue
        seen.add(q)
        out.append(dict(question=q, answer=str(int(v)), target=int(v), numbers=nums, solution=expr,
                        kind="countdown", domain="countdown", source=f"countdown{k}"))
    return out


_KK_NAMES = ["Alice", "Bruno", "Carla", "Derek", "Emily", "Felix", "Grace", "Hugo", "Irene", "Jonas", "Karen", "Lucas"]


def _kk_statements(rng, i, n, names):
    """One random statement by person i: (text, truth function of an assignment tuple).
    The speaker refers to themself as 'I'."""
    others = [j for j in range(n) if j != i]
    a = rng.choice(others + [i])
    b = rng.choice([j for j in range(n) if j != a])
    if b == i:                                     # put the speaker second: "Grace and I"
        a, b = b, a
    a, b = (b, a) if a == i else (a, b)
    ref = lambda j: "I" if j == i else names[j]
    be = lambda j: "am" if j == i else "is"
    pair = f"{ref(a)} and {ref(b)}"
    kind = rng.randrange(7)
    if kind == 0:
        return f"{ref(a)} {be(a)} a knight.", lambda s: s[a]
    if kind == 1:
        return f"{ref(a)} {be(a)} a knave.", lambda s: not s[a]
    if kind == 2:
        return f"{pair} are both knights.", lambda s: s[a] and s[b]
    if kind == 3:
        return f"At least one of {ref(a) if a != i else 'me'} and {ref(b) if b != i else 'me'} is a knave.", \
            lambda s: (not s[a]) or (not s[b])
    if kind == 4:
        return f"{pair} are the same kind.", lambda s: s[a] == s[b]
    if kind == 5:
        return f"{pair} are different kinds.", lambda s: s[a] != s[b]
    return f"If {ref(a)} {be(a)} a knight, then {ref(b)} {be(b)} a knave.", lambda s: (not s[a]) or (not s[b])


def knights_items(n_items, seed, two_frac=0.4, exclude=()):
    import itertools
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    while len(out) < n_items:
        n = 2 if rng.random() < two_frac else 3
        names = rng.sample(_KK_NAMES, n)
        sts = [_kk_statements(rng, i, n, names) for i in range(n)]
        sols = [s for s in itertools.product([True, False], repeat=n)
                if all(bool(f(s)) == s[i] for i, (_, f) in enumerate(sts))]
        if len(sols) != 1:
            continue
        sol = sols[0]
        who = ", ".join(names[:-1]) + " and " + names[-1]
        says = " ".join(f'{names[i]} says: "{t}"' for i, (t, _) in enumerate(sts))
        q = (f"On an island, every inhabitant is either a knight, who always tells the truth, or a knave, "
             f"who always lies. You meet {n} inhabitants: {who}. {says} Who is a knight and who is a knave? "
             f"Put the names of all the knights in \\boxed{{}}, separated by commas (write \\boxed{{none}} "
             f"if there are no knights).")
        if q in seen:
            continue
        seen.add(q)
        kn = [names[i] for i in range(n) if sol[i]]
        out.append(dict(question=q, answer=", ".join(kn) or "none", names=names, knights=kn,
                        kind="knights", domain="knights", source=f"knights{n}"))
    return out


# ======================================================================= loaders
def svamp(split):
    from datasets import load_dataset
    try:
        ds = load_dataset("ChilleD/SVAMP", split=split)
    except Exception as e:                             # noqa: BLE001
        raise RuntimeError(f"could not load ChilleD/SVAMP ({split}): {e}")
    out = []
    for r in ds:
        q = r.get("question_concat") or (str(r["Body"]).strip() + " " + str(r["Question"]).strip())
        a = float(r["Answer"])
        a = str(int(a)) if a == int(a) else str(a)
        out.append(dict(question=q.strip(), answer=a, kind="num", domain="svamp", source="svamp"))
    return out


def _mc_item(question, texts, labels, key, source, domain):
    letters = [chr(65 + i) for i in range(len(texts))]
    if key not in labels:
        return None
    ans = letters[labels.index(key)]
    opts = "\n".join(f"{L}. {t}" for L, t in zip(letters, texts))
    q = f"{question.strip()}\n\nOptions:\n{opts}\n\nAnswer with the letter of the correct option in \\boxed{{}}."
    return dict(question=q, answer=ans, options=list(texts), letters=letters, kind="mc", domain=domain, source=source)


def arc(split):
    from datasets import load_dataset
    out = []
    for cfgname in ["ARC-Easy", "ARC-Challenge"]:
        try:
            ds = load_dataset("allenai/ai2_arc", cfgname, split=split)
        except Exception as e:                         # noqa: BLE001
            raise RuntimeError(f"could not load allenai/ai2_arc {cfgname} ({split}): {e}")
        for r in ds:
            it = _mc_item(r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]), r["answerKey"],
                          "arc_" + cfgname.split("-")[1].lower(), "arc")
            if it:
                out.append(it)
    return out


def _tag(items, domain, kind="num"):
    return [dict(x, domain=domain, kind=x.get("kind", kind)) for x in items]


# ---------------- synthetic stand-ins for CPU smoke tests (no downloads)
def _syn_num(n, seed, domain):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        a, b = rng.randint(0, 4), rng.randint(0, 4)
        out.append(dict(question=f"What is {a} + {b}? ({domain} {rng.random():.6f})", answer=str(a + b),
                        kind="num", domain=domain, source=domain))
    return out


def _syn_mc(n, seed):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        xs = rng.sample(range(10), 4)
        it = _mc_item(f"Which number is largest? ({rng.random():.6f})", [str(x) for x in xs], list("ABCD"),
                      "ABCD"[xs.index(max(xs))], "arc_syn", "arc")
        out.append(it)
    return out


# ======================================================================= sets
def _split_counts(mix, total):
    ws = {d: w for d, w in mix.items() if w > 0}
    s = sum(ws.values())
    raw = {d: total * w / s for d, w in ws.items()}
    n = {d: int(raw[d]) for d in ws}
    for d in sorted(ws, key=lambda d: -(raw[d] - n[d]))[:total - sum(n.values())]:
        n[d] += 1
    return n


def parse_mix(s):
    if not s:
        return dict(DEFAULT_MIX)
    out = {}
    for part in s.split(","):
        k, v = part.split(":")
        assert k in DOMAINS, f"unknown domain {k}; choose from {DOMAINS}"
        out[k] = float(v)
    return out


def _mark_corrupt(pool, cfg):
    """Mark a fixed share cfg["corrupt"] of the pool (same items for every seed and arm of a data_seed)."""
    f = float(cfg.get("corrupt", 0) or 0)
    if f <= 0:
        return
    idx = random.Random(f"{cfg['data_seed']}-corrupt").sample(range(len(pool)), int(round(f * len(pool))))
    for i in idx:
        pool[i]["corrupt"] = True


def build_sets(cfg):
    """Returns probe (GSM8K train), pool (setup-dependent), test (GSM8K test) and
    evals {domain: items} (held out, identical for every setup).
    cfg["setup"] = "mixed": pool drawn per domain with weights cfg["mix"].
    cfg["setup"] = "math" : pool identical to data.rl_sets with pool_gsm_frac=0 (the MATH-only runs)."""
    n_eval = cfg.get("domain_eval_size", 150)
    target = cfg.get("target", "gsm8k")
    assert target in ("gsm8k", "countdown"), target
    if cfg["data"] == "synthetic":
        if target == "countdown":
            probe = countdown_items(cfg["probe_size"], "syn-probe-countdown")
            test = countdown_items(cfg.get("test_size") or 64, "syn-test-countdown",
                                   exclude={x["question"] for x in probe})
        else:
            probe = _tag(D._synthetic_rl(cfg["probe_size"], 1, "gsm8k"), "gsm8k")
            test = _tag(D._synthetic_rl(cfg.get("test_size") or 64, 3, "gsm8k"), "gsm8k")
        n = _split_counts(cfg["mix"] if cfg["setup"] == "mixed" else {"math": 1.0}, cfg["pool_size"])
        gen = dict(math=lambda k, s: _syn_num(k, s, "math"), svamp=lambda k, s: _syn_num(k, s, "svamp"),
                   gsm8k=lambda k, s: _syn_num(k, s, "gsm8k"), arc=lambda k, s: _syn_mc(k, s),
                   countdown=lambda k, s: countdown_items(k, s), knights=lambda k, s: knights_items(k, s))
        seeds = dict(math=11, svamp=12, gsm8k=13, arc=14, countdown=15, knights=16)
        pool = [x for d, k in n.items() for x in gen[d](k, seeds[d])]
        random.Random(cfg["data_seed"]).shuffle(pool)
        evals = {d: gen[d](min(n_eval, 16), 5000 + i) for i, d in enumerate(["math", "svamp", "countdown", "knights", "arc"])}
        _mark_corrupt(pool, cfg)
        return probe, pool, test, evals

    rng = random.Random(cfg["data_seed"])
    tr = D.gsm8k("train"); rng.shuffle(tr)                 # same order as data.rl_sets
    m = D.math_numeric(cfg["math_max_level"]); rng.shuffle(m)
    probe = _tag(tr[:cfg["probe_size"]], "gsm8k")
    assert cfg["probe_size"] <= PROBE_MAX
    # reference MATH-only pool, exactly as data.rl_sets(pool_gsm_frac=0) builds it
    math_ref = m[:512]
    rng.shuffle(math_ref)
    math_eval = random.Random(EVAL_SEED).sample(m[1024:], n_eval)
    test = D.gsm8k("test")
    if cfg.get("test_size"):
        test = test[:cfg["test_size"]]

    sv_tr, sv_te = svamp("train"), svamp("test")
    arc_tr, arc_te = arc("train"), arc("test")
    cd_eval = countdown_items(n_eval, f"eval-countdown-{EVAL_SEED}")
    cd_held = {x["question"] for x in cd_eval}
    if target == "countdown":                            # probe and test = Countdown, disjoint from everything else
        probe = countdown_items(cfg["probe_size"], f"probe-countdown-{EVAL_SEED}", exclude=cd_held)
        cd_held |= {x["question"] for x in probe}
        test = countdown_items(cfg.get("test_size") or 500, f"test-countdown-{EVAL_SEED}", exclude=cd_held)
        cd_held |= {x["question"] for x in test}
    kk_eval = knights_items(n_eval, f"eval-knights-{EVAL_SEED}")
    evals = dict(math=_tag(math_eval, "math"),
                 svamp=random.Random(EVAL_SEED).sample(sv_te, min(n_eval, len(sv_te))),
                 countdown=cd_eval, knights=kk_eval,
                 arc=random.Random(EVAL_SEED).sample(arc_te, n_eval))

    if cfg["setup"] == "math":
        assert cfg["pool_size"] <= 512
        pool = _tag(math_ref[:cfg["pool_size"]], "math")
    else:
        n = _split_counts(cfg["mix"], cfg["pool_size"])
        pool = []
        for d, k in n.items():
            r = random.Random(f"{cfg['data_seed']}-{d}")
            if d == "math":
                src = _tag(math_ref, "math")[:k]            # a subset of the MATH-only pool
            elif d == "svamp":
                src = list(sv_tr); r.shuffle(src); src = src[:k]
            elif d == "arc":
                src = list(arc_tr); r.shuffle(src); src = src[:k]
            elif d == "gsm8k":
                src = _tag(tr[PROBE_MAX:PROBE_MAX + k], "gsm8k")
            elif d == "countdown":
                src = countdown_items(k, f"{cfg['data_seed']}-countdown", exclude=cd_held)
            elif d == "knights":
                src = knights_items(k, f"{cfg['data_seed']}-knights", exclude={x["question"] for x in kk_eval})
            assert len(src) == k, f"domain {d}: wanted {k} items, got {len(src)}"
            pool += src
        random.Random(f"{cfg['data_seed']}-pool").shuffle(pool)
    _mark_corrupt(pool, cfg)
    num_like = [x for x in probe + pool if x.get("kind", "num") == "num"]
    D.check_no_overlap(num_like, test)
    if target == "countdown":
        cq = {x["question"] for x in test}
        assert not (cq & {x["question"] for x in probe + pool}), "Countdown test overlaps the probe or the pool"
    pq = {D._norm(x["question"]) for x in pool}
    for d, items in evals.items():
        both = pq & {D._norm(x["question"]) for x in items}
        assert not both, f"{len(both)} pool items are in the {d} eval set"
    return probe, pool, test, evals


def datacheck(cfg):
    """Build the sets, print counts and examples, and check every checker on known answers."""
    from collections import Counter
    probe, pool, test, evals = build_sets(cfg)
    print(f"setup={cfg['setup']} probe={len(probe)} pool={len(pool)} test={len(test)}")
    print("pool by domain:", dict(Counter(x["domain"] for x in pool)))
    print("pool by source:", dict(Counter(x["source"] for x in pool)))
    print("eval sets:", {d: len(v) for d, v in evals.items()})
    ok = True
    for d in sorted({x["domain"] for x in pool} | set(evals)):
        items = [x for x in pool if x["domain"] == d] + evals.get(d, [])
        good = 0
        for x in items:
            k = x.get("kind", "num")
            if k == "countdown":
                txt = f"so \\boxed{{{x['solution']}}}"
            elif k == "knights":
                txt = f"\\boxed{{{x['answer']}}}"
            elif k == "mc":
                txt = f"The answer is \\boxed{{{x['answer']}}}"
            else:
                txt = f"\\boxed{{{x['answer']}}}"
            good += check(txt, x) == 1.0
        bad_ctrl = sum(check("\\boxed{12345}", x) for x in items[:50])
        print(f"  {d:10s} n={len(items):5d} reference answer accepted {good}/{len(items)}; "
              f"wrong answer accepted {int(bad_ctrl)}/{min(50, len(items))}")
        ok &= good == len(items)
        ex = items[0]
        print("     e.g.", ex["question"][:300].replace("\n", " | "), "->", ex["answer"])
    print("DATA CHECK", "PASSED" if ok else "FAILED")
    return ok
