"""Tables and figures for the three notebooks."""
import json
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 10})


def bar_methods(rows, t, path, title):
    """Final GSM8K test accuracy per cell: mean +/- SE and each seed."""
    t = t.sort_values("final_acc")
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(t) + 1.5))
    y = np.arange(len(t))
    ax.barh(y, t.final_acc, xerr=t.final_se.fillna(0), color="#7a9cc6", alpha=0.85, capsize=3)
    for i, cell in enumerate(t.cell):
        xs = [r["final_acc"] for r in rows if r["cell"] == cell]
        ax.scatter(xs, [i] * len(xs), color="k", s=10, zorder=3)
    base = np.mean([r["base_acc"] for r in rows])
    ax.axvline(base, color="gray", ls="--", lw=1, label=f"base model {base:.3f}")
    ax.set_yticks(y); ax.set_yticklabels(t.cell, fontsize=8)
    lo = min(base, (t.final_acc - t.final_se.fillna(0)).min()) - 0.02
    ax.set_xlim(max(0, lo), None)
    ax.set_xlabel(f"GSM8K test accuracy (greedy, n={rows[0]['n_test']})"); ax.set_title(title); ax.legend(loc="lower right")
    fig.tight_layout(); fig.savefig(path); plt.show()


def sft_plots(rows, t, path):
    """Left: gain vs total scoring seconds (the cost axis). Right: mean gain on the depth x R grid."""
    import pandas as pd
    df = pd.DataFrame(rows)
    g = df[df.method == "grad"].copy()
    rnd = df[df.method == "random"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    if len(g):
        g["d"] = g.depth.fillna(-1).astype(int)
        agg = g.groupby(["d", "R"]).agg(gain=("gain", "mean"), se=("gain", lambda x: x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0),
                                        cost=("score_seconds", "mean")).reset_index()
        marks = {r: m for r, m in zip(sorted(agg.R.unique()), "osD^v")}
        cols = {d: c for d, c in zip(sorted(agg.d.unique()), ["#d1495b", "#edae49", "#00798c", "#30638e", "#003d5b"])}
        for _, r in agg.iterrows():
            lab = f"d={'all' if r.d < 0 else r.d}, R={r.R}"
            ax[0].errorbar(r.cost, r.gain, yerr=r.se, fmt=marks[r.R], color=cols[r.d], ms=7, capsize=3, label=lab)
        ax[0].set_xscale("log")
        piv = agg.pivot(index="d", columns="R", values="gain")
        im = ax[1].imshow(piv.values, cmap="RdBu", vmin=-abs(piv.values).max(), vmax=abs(piv.values).max())
        ax[1].set_xticks(range(len(piv.columns))); ax[1].set_xticklabels(piv.columns)
        ax[1].set_yticks(range(len(piv.index))); ax[1].set_yticklabels(["all" if d < 0 else d for d in piv.index])
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                if v == v:
                    ax[1].text(j, i, f"{100 * v:+.1f}", ha="center", va="center", fontsize=9)
        ax[1].set_xlabel("rescore interval R (steps)"); ax[1].set_ylabel("depth d (top blocks)")
        ax[1].set_title("mean gain in GSM8K accuracy (points)"); fig.colorbar(im, ax=ax[1])
    if len(rnd):
        ax[0].axhline(rnd.gain.mean(), color="gray", ls="--", label=f"random {rnd.gain.mean():+.3f}")
    ax[0].set_xlabel("scoring seconds per run (log)"); ax[0].set_ylabel("gain in GSM8K test accuracy")
    ax[0].set_title("accuracy gain vs scoring cost"); ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(path); plt.show()


def reliability_plots(summ, path):
    import pandas as pd
    df = pd.DataFrame(summ["rows"])
    gd = df[df.score == "grad_cos"]
    Gs = summ["Gs"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    for k, (col, ttl) in enumerate([("spearman", "Spearman between two independent scorings"),
                                    ("top_overlap", "top-set overlap between two scorings")]):
        piv = gd.pivot(index="candG", columns="probeG", values=col).loc[Gs, Gs]
        im = ax[k].imshow(piv.values, cmap="viridis", vmin=0, vmax=1, origin="lower")
        ax[k].set_xticks(range(len(Gs))); ax[k].set_xticklabels(Gs); ax[k].set_yticks(range(len(Gs))); ax[k].set_yticklabels(Gs)
        for i in range(len(Gs)):
            for j in range(len(Gs)):
                ax[k].text(j, i, f"{piv.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=9)
        ax[k].set_xlabel("probe G (answers per probe prompt)"); ax[k].set_ylabel("candidate G"); ax[k].set_title(ttl, fontsize=9)
        fig.colorbar(im, ax=ax[k])
    for pG in Gs:
        s = gd[gd.probeG == pG].sort_values("answers_per_rescore")
        ax[2].plot(s.answers_per_rescore, s.spearman, "o-", label=f"grad, probe G={pG}")
    ln = df[df.score == "learnability"].sort_values("answers_per_rescore")
    ax[2].plot(ln.answers_per_rescore, ln.spearman, "k^--", label="learnability p(1-p)")
    ax[2].set_xscale("log"); ax[2].set_xlabel("answers generated per rescore"); ax[2].set_ylabel("Spearman")
    ax[2].set_title("reliability vs answer budget", fontsize=9); ax[2].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.show()
