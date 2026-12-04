"""Make every figure for the presentation from the results folders.

Usage (from the repo root, on the machine that has results/):
    python figures/make_figures.py                      # reads results/*, writes figures/out/
    python figures/make_figures.py --results "results/*" "other/*" --out figures/out
    python figures/make_figures.py --snapshot figures/snapshot_2026-12-04.txt   # numbers from a pasted report
    python figures/make_figures.py --full           # full 1,319-question test set (after `bash run.sh evalfull`),
                                                    # writes figures/out_full/ so figures/out/ is never overwritten

Needs only numpy, pandas and matplotlib. The dataset statistics (and the
difficulty breakdown by number of solution steps) also need GSM8K and Alpaca:
they come from Hugging Face `datasets` if it is installed (and cached), otherwise
from the public GitHub copies of the same data, otherwise those figures are skipped.

Learnability arms are left out of every figure unless --include-learnability is given.

Figures (all PNG, white background, 10 x 5.6 in):
  fig01_rlvr_gain.png             RLVR: GSM8K accuracy gain over the run's own base model, per arm, both pools
  fig02_rlvr_vs_random.png        RLVR: accuracy minus random on the same seed, per arm, both pools
  fig03_reliability_heatmap.png   Spearman between two independent gradient scorings, candidate G x probe G
  fig04_reliability_lines.png     same as lines vs candidate G, plus top-15% overlap vs chance
  fig05_rlvr_cost.png             where RLVR scoring time goes (answer generation vs backward vs training)
  fig06_sft_depth_rescore.png     SFT (Alpaca-only pool): accuracy minus random, depth x R, at 60 and 200 steps
  fig07_sft_steps.png             SFT: the same four arms from 60 to 200 steps (stale rescoring collapses)
  fig08_sft_pool_with_gsm.png     SFT with ~5% GSM8K solutions in the pool (60 steps), vs random
  fig09_difficulty_base_<exp>.png test questions split by the base model: newly solved vs newly broken, per arm
  fig10_difficulty_steps_<exp>.png accuracy change by number of solution steps (exp = rlvr_mixed, rlvr_mathonly, sft200)
  fig11_selected_difficulty.png   RLVR: success rate of the prompts gradient selection picks vs the pool, over training
  fig12_dataset_lengths.png       response length of Alpaca-cleaned vs GSM8K worked solutions
  dataset_examples.txt            short example prompt/response pairs from both datasets
  figures_summary.txt             the numbers behind every figure
"""
import argparse
import glob
import json
import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------- style
ACCENT = "#1F4E79"      # gradient selection (deep / all layers)
ACCENT2 = "#7FA3C8"     # second gradient arm (top 5%, or shallow)
GREY = "#8C8C8C"        # random
LIGHT = "#D9D9D9"
DARK = "#333333"
W, H = 10, 5.6

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "DejaVu Sans", "font.size": 15, "axes.titlesize": 17, "axes.labelsize": 16,
    "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": DARK,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#E6E6E6", "grid.linewidth": 1.0,
    "axes.axisbelow": True, "hatch.color": "white", "hatch.linewidth": 1.5,
})

EVAL_NOISE = 2.0   # points: the same untrained model scored 47.8 and 49.4 on different runs
SUMMARY = []


def note(*a):
    s = " ".join(str(x) for x in a)
    SUMMARY.append(s)
    print(s)


def se(x):
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


# ---------------------------------------------------------------- arm names
def is_learn(cell):
    return cell.startswith("learn")


def arm_label(cell):
    if cell == "random":
        return "Random"
    if cell.startswith("learn"):
        m = re.search(r"top([\d.]+)", cell)
        return f"Learnability (top {float(m.group(1)) * 100:.0f}%)" if m else "Learnability"
    m = re.match(r"grad_d(\w+?)_R(\d+)(?:_cG(\d+)_pG(\d+))?_top([\d.]+)", cell)
    if not m:
        return cell
    d, R, cG, pG, top = m.groups()
    if cG:  # RLVR
        return f"Gradient (top {float(top) * 100:.0f}%)"
    depth = "all layers" if d == "all" else f"top {d} blocks"
    return f"{'Deep' if d == 'all' else 'Shallow'} ({depth}), R={R}"


def rl_order(cell):
    if cell == "random":
        return 0
    if cell.startswith("learn"):
        return 3
    m = re.search(r"top([\d.]+)", cell)
    return 1 if m and float(m.group(1)) > 0.1 else 2


def rl_color(cell):
    if cell == "random":
        return GREY, None
    if cell.startswith("learn"):
        return LIGHT, None
    m = re.search(r"top([\d.]+)", cell)
    return (ACCENT, None) if m and float(m.group(1)) > 0.1 else (ACCENT2, None)


def sft_key(cell):
    m = re.match(r"grad_d(\w+?)_R(\d+)_top", cell)
    return (m.group(1), int(m.group(2))) if m else None


def sft_style(cell):
    d, R = sft_key(cell)
    return (ACCENT if d == "all" else ACCENT2), ("//" if R >= 30 else None)


SFT_ORDER = [("all", 10), ("all", 30), ("2", 10), ("2", 30)]


# ---------------------------------------------------------------- loading
def exp_of(folder):
    return re.sub(r"_node\d+$", "", os.path.basename(folder.rstrip("/")))


def load_results(patterns):
    """Rows (one per finished job) and reliability summaries from results folders."""
    dirs = sorted({d for p in patterns for d in glob.glob(p) if os.path.isdir(d)})
    rows, rel, seen, missing = [], {}, set(), {}
    for d in dirs:
        exp = exp_of(d)
        for f in sorted(glob.glob(os.path.join(d, "*", "summary.json"))):
            if os.sep + "reliability" + os.sep in f:
                continue
            s = json.load(open(f))
            if (exp, s["name"]) in seen:
                continue
            seen.add((exp, s["name"]))
            r = dict(exp=exp, cell=s["cell"], seed=s["seed"], base=100 * s["base_acc"], final=100 * s["final_acc"],
                     n_test=s.get("n_test"), _dir=os.path.dirname(f), _root=d, summary=s)
            if ARGS.full:                               # full 1,319-question scores from evalfull.py
                ff = os.path.join(r["_dir"], "summary_full.json")
                if not os.path.exists(ff):
                    missing.setdefault(exp, []).append(s["name"])
                    continue
                full = json.load(open(ff))
                r.update(base=100 * full["base_full_acc"], final=100 * full["full_acc"], n_test=full["n_full"])
            rows.append(r)
        f = os.path.join(d, "reliability", "summary.json")
        if os.path.exists(f):
            rel[exp] = json.load(open(f))
    for exp, names in sorted(missing.items()):
        note(f"--full: {len(names)} job(s) in {exp} have no summary_full.json and are LEFT OUT "
             f"(run `bash run.sh evalfull`): {', '.join(sorted(names))}")
    return rows, rel


def load_snapshot(path):
    """Parse the text printed by `bash run.sh report` (per-seed gains and base accuracy)."""
    rows, rel_rows, exp, n_test = [], [], None, None
    for line in open(path):
        m = re.match(r"=== (\S+)\s+\((\d+) finished jobs, (\d+) test questions\)", line)
        if m:
            exp, n_test = m.group(1), int(m.group(3)); continue
        if line.startswith("=== reliability"):
            exp = "__rel__"; continue
        if exp == "__rel__":
            m = re.match(r"\s+(\S+)\s+candG=\s*(\d+)\s+probeG=\s*(\d+)\s+answers=\s*(\d+)\s+spearman=([+-][\d.]+)"
                         r"\s+top_overlap=([\d.]+)", line)
            if m:
                rel_rows.append(dict(score=m.group(1), candG=int(m.group(2)), probeG=int(m.group(3)),
                                     answers_per_rescore=int(m.group(4)), spearman=float(m.group(5)),
                                     top_overlap=float(m.group(6))))
            continue
        if exp is None or not line.strip() or line.startswith("arm "):
            continue
        parts = line.split()
        if len(parts) < 4 or not parts[1].isdigit():
            continue
        base = float(parts[2])
        for sg in re.findall(r"s(\d+):([+-][\d.]+)", line):
            rows.append(dict(exp=exp, cell=parts[0], seed=int(sg[0]), base=base, final=base + float(sg[1]),
                             n_test=n_test))
    rel = {"groupsize_s100": dict(rows=rel_rows, Gs=sorted({r["candG"] for r in rel_rows}))} if rel_rows else {}
    return rows, rel


def frame(rows, exp, learn=False):
    df = pd.DataFrame([r for r in rows if r["exp"] == exp])
    if df.empty:
        return df
    if not learn:
        df = df[~df.cell.map(is_learn)]
    df["gain"] = df.final - df.base
    rnd = df[df.cell == "random"].set_index("seed").final
    df["vs_random"] = [f - rnd.get(s, np.nan) for f, s in zip(df.final, df.seed)]
    return df


def n_test_of(rows, exp):
    n = sorted({r["n_test"] for r in rows if r["exp"] == exp and r.get("n_test")})
    return f"{n[0]:,}" if len(n) == 1 else "/".join(f"{x:,}" for x in n)


def save(fig, out, name):
    if ARGS.full and name.startswith(("fig01", "fig02", "fig06", "fig07", "fig08", "fig09", "fig10")):
        fig.text(0.995, -0.09, "FULL GSM8K test set: 1,319 questions", ha="right", va="top", fontsize=12,
                 color=ACCENT, fontweight="bold", transform=fig.transFigure)
    p = os.path.join(out, name)
    fig.savefig(p, dpi=ARGS.dpi, bbox_inches="tight")
    plt.close(fig)
    note(f"  wrote {p}")


# ---------------------------------------------------------------- bar panel helper
def bar_panel(ax, df, cells, col, labels, colors, hatches=None, fs=13):
    """Bars = mean over seeds, error bar = SE, white dots = seeds. The mean, SE and number of
    seeds go under each tick label so nothing overlaps the data."""
    rng = np.random.default_rng(0)
    ticks = []
    for i, c in enumerate(cells):
        v = df[df.cell == c][col].dropna().values
        if len(v) == 0:
            ticks.append(f"{labels[i]}\nnot run"); continue
        m, e = v.mean(), se(v)
        ax.bar(i, m, width=0.62, color=colors[i], hatch=(hatches[i] if hatches else None), edgecolor="white",
               zorder=2)
        if len(v) > 1:
            ax.errorbar(i, m, yerr=e, color=DARK, capsize=6, lw=1.6, zorder=4)
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(v)), v, s=34, facecolor="white", edgecolor=DARK, lw=1.3,
                   zorder=5)
        stat = f"{m:+.1f}" + ((f" ± {e:.1f}" if fs >= 13 else f"±{e:.1f}") if len(v) > 1 else "")
        ticks.append(f"{labels[i]}\n{stat}\n(n={len(v)})")
    ax.axhline(0, color=DARK, lw=1)
    ax.set_xticks(np.arange(len(cells)))
    ax.set_xticklabels(ticks, fontsize=fs)
    ax.set_xlim(-0.6, len(cells) - 0.4)


def noise_band(ax, label=True):
    """Grey band: +-2 points, the run-to-run evaluation noise of the same model (explained in each footer)."""
    ax.axhspan(-EVAL_NOISE, EVAL_NOISE, color="#F2F2F2", zorder=0)


def wrap(s):
    return s.replace(" (", "\n(")


# ---------------------------------------------------------------- RLVR
RL_POOLS = [("rlvr_s100", "Mixed pool (30% GSM8K + 70% MATH)"), ("rlvr_nogsm_s100", "MATH-only pool")]


def fig_rlvr(rows, out, col, name, ylabel, title):
    pools = [(e, t) for e, t in RL_POOLS if not frame(rows, e).empty]
    if not pools:
        note(f"{name}: skipped (no {', '.join(e for e, _ in RL_POOLS)} results)"); return
    fig, axs = plt.subplots(1, len(pools), figsize=(W, H), sharey=True, squeeze=False)
    for ax, (exp, ttl) in zip(axs[0], pools):
        df = frame(rows, exp, ARGS.include_learnability)
        cells = sorted(df.cell.unique(), key=rl_order)
        if col == "vs_random":
            cells = [c for c in cells if c != "random"]
        bar_panel(ax, df, cells, col, [wrap(arm_label(c)) for c in cells], [rl_color(c)[0] for c in cells])
        noise_band(ax, ax is axs[0][-1])
        ax.set_title(ttl, fontsize=15)
        note(f"{name} [{exp}] " + "; ".join(
            f"{arm_label(c)}: {df[df.cell == c][col].mean():+.1f} ± {se(df[df.cell == c][col]):.1f} (n={len(df[df.cell == c])})"
            for c in cells))
    axs[0][0].set_ylabel(ylabel)
    n_test = n_test_of(rows, pools[0][0])
    fig.suptitle(title, fontsize=17, x=0.02, ha="left", y=1.02)
    fig.text(0.02, -0.03, f"Qwen2.5-0.5B-Instruct + LoRA, RLOO, 100 steps. GSM8K test, greedy, {n_test} questions. "
             "Bars: mean ± SE over n seeds; dots: seeds; grey band: ±2 pt eval noise.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, name)


# ---------------------------------------------------------------- reliability
def rel_frame(rel):
    for exp in ["groupsize_s100", "groupsize_fast"] + sorted(rel):
        if exp in rel:
            return exp, pd.DataFrame(rel[exp]["rows"]), rel[exp]
    return None, None, None


def fig_reliability(rel, out):
    exp, df, summ = rel_frame(rel)
    if df is None:
        note("fig03/fig04: skipped (no reliability/summary.json)"); return
    gd = df[df.score == "grad_cos"]
    Gs = sorted(gd.candG.unique())
    piv = gd.pivot(index="candG", columns="probeG", values="spearman").loc[Gs, Gs]
    fig, ax = plt.subplots(figsize=(W, H))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("acc", ["#FFFFFF", ACCENT])
    lim = 1.0
    im = ax.imshow(np.clip(piv.values, 0, None), cmap=cmap, vmin=0, vmax=lim, origin="lower", aspect="auto")
    for i in range(len(Gs)):
        for j in range(len(Gs)):
            v = piv.values[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=15, color="white" if v > 0.55 else DARK)
    ax.set_xticks(range(len(Gs))); ax.set_xticklabels(Gs)
    ax.set_yticks(range(len(Gs))); ax.set_yticklabels(Gs)
    ax.set_xlabel("probe G (answers per GSM8K probe prompt)")
    ax.set_ylabel("candidate G (answers per pool prompt)")
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04)
    cb.set_label("Spearman (negatives shown as 0)", fontsize=13)
    ax.set_title("Do two independent gradient scorings rank the pool the same way?", loc="left", fontsize=16)
    pool = f", pool of {summ['pool']} prompts" if summ.get("pool") else ""
    fig.text(0.01, -0.02, f"Spearman rank correlation between two scorings from disjoint answers{pool}. "
             "1 = identical ranking, 0 = unrelated.",
             fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig03_reliability_heatmap.png")
    note("fig03 spearman (rows candG, cols probeG):\n" + piv.round(3).to_string())

    fig, axs = plt.subplots(1, 2, figsize=(W, H))
    shades = dict(zip(sorted(gd.probeG.unique()), ["#C9D7E6", "#93B0CE", "#5A86B2", ACCENT]))
    for pG in sorted(gd.probeG.unique()):
        s = gd[gd.probeG == pG].sort_values("candG")
        for k, col in enumerate(["spearman", "top_overlap"]):
            axs[k].plot(s.candG, s[col], "o-", color=shades[pG], lw=2.2, ms=7, label=f"probe G = {pG}")
    ln = df[df.score == "learnability"].sort_values("candG")
    if ARGS.include_learnability and len(ln):
        for k, col in enumerate(["spearman", "top_overlap"]):
            axs[k].plot(ln.candG, ln[col], "^--", color=GREY, lw=1.8, label="learnability p(1-p)")
    top_frac = 0.15
    axs[1].axhline(top_frac, color=GREY, ls="--", lw=1.4)
    axs[1].text(Gs[-1], top_frac + 0.01, "chance (random ranking)", ha="right", va="bottom", fontsize=11, color=GREY)
    axs[0].axhline(0, color=DARK, lw=1)
    for ax, ttl, yl in [(axs[0], "Rank agreement", "Spearman"),
                        (axs[1], "Same top 15%?", "overlap of top-15% sets")]:
        ax.set_xscale("log", base=2); ax.set_xticks(Gs); ax.set_xticklabels(Gs)
        ax.set_xlabel("candidate G (answers per pool prompt)"); ax.set_ylabel(yl)
        ax.set_title(ttl, loc="left", fontsize=16); ax.set_ylim(-0.25 if ax is axs[0] else 0, 1.0)
    axs[0].legend(loc="upper left", frameon=False, fontsize=12)
    fig.text(0.01, -0.02, "Two scorings of the same pool from disjoint answers of the base model. "
             "Higher = the score is reproducible, not sampling noise.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig04_reliability_lines.png")


# ---------------------------------------------------------------- cost
# Fallback only: per-prompt timings measured in the Dec 1 Colab calibration run (exp05, G=4 answers,
# Qwen2.5-0.5B-Instruct): sampling 1.77 s / prompt, backward 0.19 s (top 1 block) to 0.35 s (all 24 blocks).
CALIB = dict(gen=1.77, bwd_shallow=0.19, bwd_deep=0.35)


def fig_cost(rows, out):
    recs = []
    for r in rows:
        s = r.get("summary") or {}
        c = s.get("cost")
        if not c or s.get("method") != "grad" or r["exp"] not in ("rlvr_s100", "rlvr_nogsm_s100"):
            continue
        recs.append(dict(exp=r["exp"], cell=r["cell"], gen=c["score_gen"], bwd=c["score_bwd"], train=c["train"],
                         n=c["n_rescores"]))
    fig, ax = plt.subplots(figsize=(W, H))
    if recs:
        df = pd.DataFrame(recs)
        g = df.groupby(["exp", "cell"]).mean(numeric_only=True).reset_index()
        g["label"] = [f"{arm_label(c)}\n{'mixed' if e == 'rlvr_s100' else 'MATH-only' if 'nogsm' in e else e}"
                      for e, c in zip(g.exp, g.cell)]
        g = g.sort_values(["exp", "cell"], ascending=[False, False])
        y = np.arange(len(g))
        mins = lambda v: v / 60
        ax.barh(y, mins(g.gen), color=ACCENT, label="scoring: generate answers")
        ax.barh(y, mins(g.bwd), left=mins(g.gen), color=ACCENT2, label="scoring: backward passes (+ rewards)")
        ax.barh(y, mins(g.train), left=mins(g.gen + g.bwd), color=LIGHT, label="training steps")
        for i, (a, b, t) in enumerate(zip(g.gen, g.bwd, g.train)):
            ax.text(mins(a + b + t) + 0.5, i, f"generation = {100 * a / (a + b):.0f}% of scoring",
                    va="center", fontsize=12, color=DARK)
            note(f"fig05 {g.label.iloc[i].replace(chr(10), ' ')}: gen {a:.0f}s, bwd {b:.0f}s, train {t:.0f}s; "
                 f"generation share of scoring {100 * a / (a + b):.1f}%")
        ax.set_yticks(y); ax.set_yticklabels(g.label, fontsize=12)
        ax.set_xlabel("minutes per run (mean over seeds)")
        ax.grid(axis="x", color="#E6E6E6"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, mins((g.gen + g.bwd + g.train).max()) * 1.45)
        ax.legend(loc="lower right", frameon=False)
        ax.set_title("Where the time goes in gradient selection for RLVR", loc="left")
        fig.text(0.01, -0.02, "Measured in the runs (summary.json cost). Backward time includes reward checking.",
                 fontsize=11, color=GREY, ha="left")
    else:
        g, bs, bd = CALIB["gen"], CALIB["bwd_shallow"], CALIB["bwd_deep"]
        labels = ["Shallow scoring\n(top 1 block)", "Deep scoring\n(all 24 blocks)"]
        y = np.arange(2)
        ax.barh(y, [g, g], color=ACCENT, label="generate answers")
        ax.barh(y, [bs, bd], left=[g, g], color=ACCENT2, label="backward pass")
        for i, b in enumerate([bs, bd]):
            ax.text(g + b + 0.04, i, f"{g + b:.2f} s  (generation {100 * g / (g + b):.0f}%)", va="center",
                    fontsize=14)
        ax.text(0.99, 0.5, f"deep / shallow cost = {(g + bd) / (g + bs):.2f}x", transform=ax.transAxes,
                ha="right", va="center", fontsize=16, color=ACCENT, fontweight="bold")
        ax.set_yticks(y); ax.set_yticklabels(labels)
        ax.set_xlabel("seconds to score one pool prompt (G = 4 answers)")
        ax.grid(axis="x", color="#E6E6E6"); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, (g + bd) * 1.6)
        ax.legend(loc="upper left", frameon=False, bbox_to_anchor=(0, -0.13), ncol=2)
        ax.set_title("In RLVR, scoring cost is answer generation, not backprop depth", loc="left")
        fig.text(0.01, -0.08, "Timings from an earlier calibration run (Dec 1, Colab, Qwen2.5-0.5B-Instruct), "
                 "not from the 3-seed runs.", fontsize=11, color=GREY, ha="left")
        note(f"fig05 (fallback, Dec 1 calibration): gen {g}s, bwd {bs}-{bd}s per prompt; "
             f"generation share {100 * g / (g + bd):.0f}-{100 * g / (g + bs):.0f}%; deep/shallow {(g + bd) / (g + bs):.2f}x")
    fig.tight_layout()
    save(fig, out, "fig05_rlvr_cost.png")


# ---------------------------------------------------------------- SFT
def sft_cells(df):
    have = {sft_key(c): c for c in df.cell.unique() if sft_key(c)}
    return [have[k] for k in SFT_ORDER if k in have]


def sft_label(cell):
    d, R = sft_key(cell)
    return f"{'Deep' if d == 'all' else 'Shallow'}\nR={R}"


def fig_sft(rows, out):
    panels = [(e, t) for e, t in [("sft_nogsm_fast", "60 steps"), ("sft_nogsm_s200", "200 steps")]
              if not frame(rows, e).empty]
    if not panels:
        note("fig06/fig07: skipped (no sft_nogsm results)"); return
    fig, axs = plt.subplots(1, len(panels), figsize=(W, H), sharey=True, squeeze=False)
    for ax, (exp, ttl) in zip(axs[0], panels):
        df = frame(rows, exp)
        cells = sft_cells(df)
        st = [sft_style(c) for c in cells]
        bar_panel(ax, df, cells, "vs_random", [sft_label(c) for c in cells], [s[0] for s in st], [s[1] for s in st],
                  fs=12)
        noise_band(ax, ax is axs[0][-1])
        ax.set_title(ttl, fontsize=16)
        note(f"fig06 [{exp}] random gain over base {df[df.cell == 'random'].gain.mean():+.1f}; " + "; ".join(
            f"{sft_label(c).replace(chr(10), ' ')}: {df[df.cell == c].vs_random.mean():+.1f} ± "
            f"{se(df[df.cell == c].vs_random):.1f}" for c in cells))
    axs[0][0].set_ylabel("accuracy minus random (points)")
    from matplotlib.patches import Patch
    axs[0][0].legend(handles=[Patch(color=ACCENT, label="Deep: all 24 blocks"),
                               Patch(color=ACCENT2, label="Shallow: top 2 blocks"),
                               Patch(facecolor=GREY, hatch="//", edgecolor="white", label="R=30 (hatched)")],
                      loc="lower left", frameon=False, fontsize=12)
    fig.suptitle("SFT on Alpaca, selected by gradient similarity to GSM8K: depth vs rescore interval",
                 fontsize=16, x=0.02, ha="left", y=1.02)
    fig.text(0.02, -0.03, "Qwen2.5-0.5B + LoRA; keep top 10% of 500 Alpaca examples; rescore every R steps. "
             f"GSM8K test ({n_test_of(rows, panels[0][0])} questions, greedy), minus random on the same seed.\nMean ± SE over n seeds; dots: seeds. Grey band: ±2 pt evaluation noise.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig06_sft_depth_rescore.png")

    if len(panels) < 2:
        return
    a, b = frame(rows, "sft_nogsm_fast"), frame(rows, "sft_nogsm_s200")
    fig, ax = plt.subplots(figsize=(W, H))
    for k, c in enumerate(sft_cells(b)):
        col, hatch = sft_style(c)
        dx = (k - 1.5) * 3
        ys = [a[a.cell == c].vs_random.values, b[b.cell == c].vs_random.values]
        m = [y.mean() for y in ys]
        e = [se(y) for y in ys]
        ls = "--" if hatch else "-"
        ax.errorbar([60 + dx, 200 + dx], m, yerr=e, color=col, ls=ls, lw=2.6, marker="o", ms=9, capsize=6,
                    label=sft_label(c).replace("\n", ", "))
        ax.text(210, m[1], f"{sft_label(c).replace(chr(10), ', ')}  {m[1]:+.1f}", va="center", fontsize=13,
                color=col)
    noise_band(ax, False)
    ax.axhline(0, color=GREY, lw=1.5)
    ax.text(285, 0.25, "random", ha="right", va="bottom", fontsize=12, color=GREY)
    ax.set_xticks([60, 200]); ax.set_xticklabels(["60 steps", "200 steps"])
    ax.set_xlim(40, 290)
    ax.set_ylabel("accuracy minus random (points)")
    ax.set_title("Stale scores hurt more the longer you train", loc="left")
    fig.text(0.01, -0.02, "Alpaca-only pool. Mean ± SE over 3 seeds; dashed = rescore every 30 steps; "
             "grey band = ±2 pt evaluation noise.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig07_sft_steps.png")


def fig_sft_gsm(rows, out):
    df = frame(rows, "sft_fast")
    if df.empty:
        note("fig08: skipped (no sft_fast results)"); return
    fig, ax = plt.subplots(figsize=(W, H))
    cells = sft_cells(df)
    st = [sft_style(c) for c in cells]
    bar_panel(ax, df, cells, "vs_random", [sft_label(c) for c in cells], [s[0] for s in st], [s[1] for s in st])
    noise_band(ax)
    ax.set_ylabel("accuracy minus random (points)")
    rg = df[df.cell == "random"].gain
    ax.set_title(f"Pool with ~5% GSM8K solutions: random already gains {rg.mean():+.1f} over base", loc="left",
                 fontsize=16, pad=22)
    fig.text(0.01, -0.02, "60 steps. Random draws the GSM8K solutions naturally; gradient selection over-focuses. "
             "Grey band: ±2 pt eval noise.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig08_sft_pool_with_gsm.png")
    note(f"fig08 [sft_fast] random gain {rg.mean():+.1f}; " + "; ".join(
        f"{sft_label(c).replace(chr(10), ' ')}: {df[df.cell == c].vs_random.mean():+.1f}" for c in cells))


# ---------------------------------------------------------------- datasets (HF, else GitHub copies)
GH_GSM = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/{}.jsonl"
GH_ALPACA = "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json"


def _fetch(url, cache):
    os.makedirs(cache, exist_ok=True)
    p = os.path.join(cache, os.path.basename(url))
    if not os.path.exists(p):
        urllib.request.urlretrieve(url, p)
    return p


def load_gsm8k(split):
    try:
        from datasets import load_dataset
        return [dict(question=r["question"], answer=r["answer"]) for r in load_dataset("openai/gsm8k", "main", split=split)]
    except Exception as e:  # noqa: BLE001
        note(f"  (datasets gsm8k {split} unavailable: {type(e).__name__}; trying GitHub copy)")
    p = _fetch(GH_GSM.format(split), ARGS.cache)
    return [json.loads(l) for l in open(p)]


def load_alpaca():
    try:
        from datasets import load_dataset
        return [dict(r) for r in load_dataset("yahma/alpaca-cleaned", split="train")]
    except Exception as e:  # noqa: BLE001
        note(f"  (datasets alpaca-cleaned unavailable: {type(e).__name__}; trying GitHub copy)")
    return json.load(open(_fetch(GH_ALPACA, ARGS.cache)))


def n_steps(solution):
    """Reasoning steps in a GSM8K solution = lines before the '#### answer' line."""
    return len([l for l in solution.split("####")[0].strip().split("\n") if l.strip()])


def fig_datasets(out):
    try:
        gsm, al = load_gsm8k("train"), load_alpaca()
    except Exception as e:  # noqa: BLE001
        note(f"fig12: skipped (could not load GSM8K/Alpaca: {e})"); return
    al = [r for r in al if r["output"].strip()]
    gw = np.array([len(r["answer"].split()) for r in gsm])
    aw = np.array([len(r["output"].split()) for r in al])
    tok = None
    if ARGS.tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(ARGS.tokenizer)
        except Exception as e:  # noqa: BLE001
            note(f"  (tokenizer {ARGS.tokenizer} unavailable: {type(e).__name__}; using words)")
    unit = "words"
    if tok is not None:
        rng = np.random.default_rng(0)
        gi, ai = rng.choice(len(gsm), 2000, replace=False), rng.choice(len(al), 2000, replace=False)
        gw = np.array([len(tok.encode(gsm[i]["answer"])) for i in gi])
        aw = np.array([len(tok.encode(al[i]["output"])) for i in ai])
        unit = "tokens (2,000 sampled responses each)"
    fig, ax = plt.subplots(figsize=(W, H))
    hi = np.percentile(np.concatenate([gw, aw]), 98)
    bins = np.linspace(0, hi, 50)
    ax.hist(aw, bins=bins, density=True, color=GREY, alpha=0.75, label=f"Alpaca-cleaned responses (n={len(aw):,})")
    ax.hist(gw, bins=bins, density=True, color=ACCENT, alpha=0.8, label=f"GSM8K worked solutions (n={len(gw):,})")
    for v, c, nm in [(np.median(aw), GREY, "Alpaca"), (np.median(gw), ACCENT, "GSM8K")]:
        ax.axvline(v, color=c, ls="--", lw=1.8)
    ax.set_xlabel(f"response length ({unit.split(' (')[0]})"); ax.set_ylabel("share of responses")
    ax.set_yticks([])
    ax.legend(frameon=False)
    ax.set_title("Same prompt format, very different responses", loc="left")
    txt = (f"median  Alpaca {np.median(aw):.0f}   GSM8K {np.median(gw):.0f}\n"
           f"mean     Alpaca {aw.mean():.0f}   GSM8K {gw.mean():.0f}")
    ax.text(0.98, 0.62, txt, transform=ax.transAxes, ha="right", va="top", fontsize=14, family="DejaVu Sans Mono")
    fig.text(0.01, -0.02, f"Dashed lines: medians. Length in {unit}; x axis cut at the 98th percentile.",
             fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig12_dataset_lengths.png")
    steps = np.array([n_steps(r["answer"]) for r in gsm])
    calc = np.mean(["<<" in r["answer"] for r in gsm])
    digits = lambda s: bool(re.search(r"\d", s))
    note(f"fig12 response length in {unit}: Alpaca mean {aw.mean():.1f} median {np.median(aw):.0f}; "
         f"GSM8K mean {gw.mean():.1f} median {np.median(gw):.0f}")
    note(f"      GSM8K solutions: mean {steps.mean():.1f} lines/steps, {100 * calc:.0f}% have <<calculator>> "
         f"annotations, 100% end with '#### <number>'. Alpaca responses containing a digit: "
         f"{100 * np.mean([digits(r['output']) for r in al]):.0f}%; with an input field: "
         f"{100 * np.mean([bool(r['input']) for r in al]):.0f}%")

    rng = np.random.default_rng(3)
    short_g = [r for r in gsm if len(r["answer"]) < 260 and len(r["question"]) < 260]
    short_a = [r for r in al if not r["input"] and 60 < len(r["output"]) < 300 and len(r["instruction"]) < 120]
    with open(os.path.join(out, "dataset_examples.txt"), "w") as f:
        f.write("Example prompt/response pairs (randomly drawn short examples; real data)\n"
                "Prompt format used for SFT (both datasets):\n### Instruction:\n{instruction}\n\n### Response:\n"
                "{response}\n\n")
        for k, r in enumerate([short_a[i] for i in rng.choice(len(short_a), 3, replace=False)]):
            f.write(f"--- Alpaca-cleaned example {k + 1} ---\nInstruction: {r['instruction']}\nResponse: {r['output']}\n\n")
        for k, r in enumerate([short_g[i] for i in rng.choice(len(short_g), 3, replace=False)]):
            f.write(f"--- GSM8K train example {k + 1} ---\nQuestion: {r['question']}\nSolution: {r['answer']}\n\n")
        f.write(f"Response length ({unit}): Alpaca mean {aw.mean():.1f}, median {np.median(aw):.0f}; "
                f"GSM8K mean {gw.mean():.1f}, median {np.median(gw):.0f}.\n"
                f"GSM8K: {100 * calc:.0f}% of solutions use <<a*b=c>> calculator annotations; every one ends with "
                f"'#### <number>'. Mean {steps.mean():.1f} reasoning lines.\n")
    note(f"  wrote {os.path.join(out, 'dataset_examples.txt')}")


# ---------------------------------------------------------------- difficulty
def test_correct(r):
    p = os.path.join(r.get("_dir", ""), "test_correct_full.json" if ARGS.full else "test_correct.json")
    return np.array(json.load(open(p))) if os.path.exists(p) else None


def base_correct(r):
    fs = glob.glob(os.path.join(r.get("_root", ""), "base_acc_*.json"))
    if ARGS.full:                                   # evalfull.py writes results/base_full_<model>_<eval_max_new>.json
        try:
            cfg = json.load(open(os.path.join(r["_dir"], "config.json")))
            nm = f"base_full_{cfg['model'].replace('/', '_')}_{cfg.get('eval_max_new', 512)}.json"
        except Exception:  # noqa: BLE001
            return None
        root = r.get("_root", "")
        fs = [os.path.join(x, nm) for x in (os.path.dirname(root.rstrip("/")), root, "results")]
        fs = [f for f in fs if os.path.exists(f)]
    n = r.get("n_test")
    for f in fs:
        c = json.load(open(f)).get("correct")
        if c is not None and (n is None or len(c) == n):
            return np.array(c)
    return None


def difficulty_rows(rows, exp):
    out = []
    for r in rows:
        if r["exp"] != exp or (is_learn(r["cell"]) and not ARGS.include_learnability):
            continue
        tc, bc = test_correct(r), base_correct(r)
        if tc is not None and bc is not None and len(tc) == len(bc):
            out.append(dict(r, tc=tc, bc=bc))
    return out


DIFF_EXPS = [("rlvr_s100", "rlvr_mixed", "RLVR, mixed pool"), ("rlvr_nogsm_s100", "rlvr_mathonly", "RLVR, MATH-only pool"),
             ("sft_nogsm_s200", "sft200", "SFT, Alpaca-only pool, 200 steps")]


def cell_order(c):
    return rl_order(c) if not sft_key(c) else 1 + SFT_ORDER.index(sft_key(c))


def cell_color(c):
    return sft_style(c) if sft_key(c) else rl_color(c)


def short_label(c):
    return sft_label(c) if sft_key(c) else wrap(arm_label(c))


def fig_difficulty(rows, out):
    """One figure per experiment for each of two splits of the test questions:
    fig09_difficulty_base_<exp>: questions the base model got wrong (newly solved) vs right (newly broken).
    fig10_difficulty_steps_<exp>: accuracy change by number of steps in the reference solution."""
    exps = [e for e in DIFF_EXPS if difficulty_rows(rows, e[0])]
    if not exps:
        note("fig09/fig10: skipped (needs test_correct.json (test_correct_full.json with --full) per run and base_acc_*.json in the results folders; "
             "--snapshot has no per-question data)"); return
    for exp, tag, ttl in exps:
        dr = difficulty_rows(rows, exp)
        cells = sorted({r["cell"] for r in dr}, key=cell_order)
        fig, ax = plt.subplots(figsize=(W, H))
        bc0 = dr[0]["bc"]
        for i, c in enumerate(cells):
            rs = [r for r in dr if r["cell"] == c]
            fixed = np.array([100 * np.mean(r["tc"][r["bc"] == 0]) for r in rs])
            broke = np.array([-100 * np.mean(1 - r["tc"][r["bc"] == 1]) for r in rs])
            col, hatch = cell_color(c)
            for v, al in [(fixed, 1.0), (broke, 0.45)]:
                ax.bar(i, v.mean(), width=0.6, color=col, alpha=al, hatch=hatch, edgecolor="white")
                if len(v) > 1:
                    ax.errorbar(i, v.mean(), yerr=se(v), color=DARK, capsize=5, lw=1.4)
            ax.text(i + 0.32, fixed.mean() / 2, f"+{fixed.mean():.1f}", ha="left", va="center", fontsize=13)
            ax.text(i + 0.32, broke.mean() / 2, f"{broke.mean():.1f}", ha="left", va="center", fontsize=13)
            note(f"fig09 [{exp}] {short_label(c).replace(chr(10), ' ')}: solves {fixed.mean():.1f}% of base-wrong, "
                 f"breaks {-broke.mean():.1f}% of base-right (n={len(rs)} seeds; "
                 f"{int((rs[0]['bc'] == 0).sum())} base-wrong / {int(rs[0]['bc'].sum())} base-right questions)")
        ax.axhline(0, color=DARK, lw=1.2)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([f"{short_label(c)}\n(n={sum(r['cell'] == c for r in dr)})" for c in cells], fontsize=13)
        ax.set_xlim(-0.6, len(cells) - 0.1)
        ax.set_ylabel("% of test questions")
        ax.text(-0.55, ax.get_ylim()[1] * 0.97, f"newly solved (of {int((bc0 == 0).sum())} the base model missed)",
                fontsize=13, va="top", color=DARK)
        ax.text(-0.55, ax.get_ylim()[0] * 0.97, f"newly broken (of {int(bc0.sum())} the base model solved)",
                fontsize=13, va="bottom", color=DARK)
        ax.set_title(f"{ttl}: which test questions change?", loc="left")
        fig.text(0.01, -0.02, "Mean ± SE over seeds (n). Some flipping happens even without learning: "
                 "the same model scores ±2 points across runs, so compare each arm with random.",
                 fontsize=11, color=GREY, ha="left")
        fig.tight_layout()
        save(fig, out, f"fig09_difficulty_base_{tag}.png")

    try:
        test = load_gsm8k("test")
    except Exception as e:  # noqa: BLE001
        note(f"fig10: skipped (GSM8K test not available: {e})"); return
    steps = np.array([n_steps(r["answer"]) for r in test])
    edges = [(1, 2, "1-2"), (3, 3, "3"), (4, 4, "4"), (5, 99, "5+")]
    for exp, tag, ttl in exps:
        dr = difficulty_rows(rows, exp)
        st = steps[:len(dr[0]["tc"])]
        cells = sorted({r["cell"] for r in dr}, key=cell_order)
        fig, ax = plt.subplots(figsize=(W, H))
        wdt = 0.8 / len(cells)
        for i, c in enumerate(cells):
            rs = [r for r in dr if r["cell"] == c]
            col, hatch = cell_color(c)
            ms, es = [], []
            for lo, hi_, _ in edges:
                msk = (st >= lo) & (st <= hi_)
                v = np.array([100 * (r["tc"][msk].mean() - r["bc"][msk].mean()) for r in rs])
                ms.append(v.mean()); es.append(se(v) if len(v) > 1 else 0)
            xs = np.arange(len(edges)) + (i - (len(cells) - 1) / 2) * wdt
            ax.bar(xs, ms, width=wdt * 0.92, color=col, hatch=hatch, edgecolor="white",
                   label=f"{short_label(c).replace(chr(10), ' ')} (n={len(rs)})")
            ax.errorbar(xs, ms, yerr=es, fmt="none", color=DARK, capsize=3, lw=1.1)
            note(f"fig10 [{exp}] {short_label(c).replace(chr(10), ' ')}: change vs base by steps " +
                 ", ".join(f"{e[2]}: {m:+.1f}" for e, m in zip(edges, ms)))
        cnt = [int(((st >= lo) & (st <= hi_)).sum()) for lo, hi_, _ in edges]
        ax.set_xticks(range(len(edges)))
        ax.set_xticklabels([f"{e[2]} steps\n{k} questions" for e, k in zip(edges, cnt)], fontsize=13)
        ax.axhline(0, color=DARK, lw=1.2)
        ax.set_ylabel("accuracy change vs base (points)")
        ax.legend(frameon=False, fontsize=12, loc="best", ncol=1)
        ax.set_title(f"{ttl}: change by problem difficulty", loc="left")
        fig.text(0.01, -0.02, "GSM8K test questions grouped by the number of lines in the reference solution. "
                 "Mean ± SE over seeds (n); small groups are noisy.",
                 fontsize=11, color=GREY, ha="left")
        fig.tight_layout()
        save(fig, out, f"fig10_difficulty_steps_{tag}.png")


def read_jsonl(p):
    out = []
    for l in open(p):
        try:
            out.append(json.loads(l))
        except json.JSONDecodeError:
            pass
    return out


def fig_selected(rows, out):
    """Success rate p of the prompts gradient selection picks (sel_p) vs the pool mean (pool_p), per rescore."""
    data = {}
    for r in rows:
        if r["exp"] not in ("rlvr_s100", "rlvr_nogsm_s100") or not r["cell"].startswith("grad"):
            continue
        p = os.path.join(r.get("_dir", ""), "metrics.jsonl")
        if not os.path.exists(p):
            continue
        for m in read_jsonl(p):
            if m.get("rescore") and "sel_p" in m:
                data.setdefault((r["exp"], r["cell"]), []).append(
                    (m["step"], m["sel_p"], m["pool_p"], m.get("sel_gsm", np.nan), m.get("zero_signal", np.nan)))
    if not data:
        note("fig11: skipped (no metrics.jsonl rescore records)"); return
    exps = [e for e, _ in RL_POOLS if any(k[0] == e for k in data)]
    fig, axs = plt.subplots(1, len(exps), figsize=(W, H), sharey=True, squeeze=False)
    for ax, exp in zip(axs[0], exps):
        pool_drawn = False
        for (e, c), recs in sorted(data.items(), key=lambda kv: rl_order(kv[0][1])):
            if e != exp:
                continue
            df = pd.DataFrame(recs, columns=["step", "sel_p", "pool_p", "sel_gsm", "zero"])
            g = df.groupby("step").agg(["mean", lambda x: se(x) if len(x) > 1 else 0])
            col = rl_color(c)[0]
            ax.errorbar(g.index, 100 * g.sel_p["mean"], yerr=100 * g.sel_p.iloc[:, 1], color=col, marker="o",
                        lw=2.2, capsize=3, label=f"selected, {arm_label(c)}")
            if not pool_drawn:
                ax.plot(g.index, 100 * g.pool_p["mean"], color=GREY, ls="--", lw=2, marker="s", label="whole pool")
                pool_drawn = True
            note(f"fig11 [{exp}] {arm_label(c)}: selected p {100 * df.sel_p.mean():.0f}% vs pool "
                 f"{100 * df.pool_p.mean():.0f}%; GSM8K share of selection {100 * df.sel_gsm.mean():.0f}%; "
                 f"pool prompts with zero signal {100 * df.zero.mean():.0f}%")
        ax.set_xlabel("training step (rescore)")
        ax.set_title("Mixed pool" if exp == "rlvr_s100" else "MATH-only pool", fontsize=15)
        ax.set_ylim(0, 100)
    axs[0][0].set_ylabel("success rate of the model on\nthese prompts (%, 8 answers each)", fontsize=14)
    axs[0][-1].legend(frameon=False, fontsize=12, loc="lower right")
    fig.suptitle("How hard are the prompts gradient selection picks?", fontsize=16, x=0.02, ha="left", y=1.02)
    fig.text(0.02, -0.03, "p = share of the candidate answers that are correct at the time of scoring. "
             "Mean ± SE over seeds.", fontsize=11, color=GREY, ha="left")
    fig.tight_layout()
    save(fig, out, "fig11_selected_difficulty.png")


# ---------------------------------------------------------------- main
def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", nargs="+", default=["results/*"], help="results folder globs (default results/*)")
    ap.add_argument("--snapshot", default=None, help="use a saved `run.sh report` text instead of results folders")
    ap.add_argument("--out", default=None, help="default figures/out, or figures/out_full with --full")
    ap.add_argument("--full", action="store_true",
                    help="use the full 1,319-question scores from `bash run.sh evalfull` (summary_full.json)")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--include-learnability", action="store_true", help="also show learnability arms (off by default)")
    ap.add_argument("--no-datasets", action="store_true", help="skip figures that need GSM8K/Alpaca text")
    ap.add_argument("--tokenizer", default=None, help="e.g. Qwen/Qwen2.5-0.5B to count tokens instead of words")
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/p6_figures"), help="download cache for GitHub copies")
    ARGS = ap.parse_args()
    if ARGS.out is None:
        ARGS.out = "figures/out_full" if ARGS.full else "figures/out"
    if ARGS.full and ARGS.snapshot:
        sys.exit("--full reads summary_full.json from results folders; it cannot be combined with --snapshot")
    os.makedirs(ARGS.out, exist_ok=True)
    if ARGS.snapshot:
        rows, rel = load_snapshot(ARGS.snapshot)
        note(f"source: snapshot {ARGS.snapshot} ({len(rows)} runs)")
    else:
        rows, rel = load_results(ARGS.results)
        note(f"source: {ARGS.results}{' [FULL 1,319-question test set]' if ARGS.full else ''} ({len(rows)} finished runs, reliability in: {sorted(rel) or 'none'})")
    if not rows and not rel:
        sys.exit("no results found; pass --results or --snapshot")
    note(f"experiments: {sorted({r['exp'] for r in rows})}")
    note(f"learnability arms {'INCLUDED' if ARGS.include_learnability else 'excluded'}")

    fig_rlvr(rows, ARGS.out, "gain", "fig01_rlvr_gain.png", "accuracy gain over base model (points)",
             "RLVR: GSM8K test accuracy gain after training")
    fig_rlvr(rows, ARGS.out, "vs_random", "fig02_rlvr_vs_random.png", "accuracy minus random (points)",
             "RLVR: gradient selection vs random prompts (same seed)")
    fig_reliability(rel, ARGS.out)
    fig_cost(rows, ARGS.out)
    fig_sft(rows, ARGS.out)
    fig_sft_gsm(rows, ARGS.out)
    fig_difficulty(rows, ARGS.out)
    fig_selected(rows, ARGS.out)
    if not ARGS.no_datasets:
        fig_datasets(ARGS.out)
    with open(os.path.join(ARGS.out, "figures_summary.txt"), "w") as f:
        f.write("\n".join(SUMMARY) + "\n")
    print(f"\nall done; numbers in {os.path.join(ARGS.out, 'figures_summary.txt')}")


ARGS = None
if __name__ == "__main__":
    main()
