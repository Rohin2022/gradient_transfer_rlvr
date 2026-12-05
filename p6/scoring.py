"""Prompt scores computed from per-answer statistics, including noise-aware scoring
and the in-run split-half "judge". Pure numpy, no model needed (so every score below can
be recomputed later from the saved scores_step*.npz files).

Inputs for one rescore, per candidate prompt q (G answers each):
  r[q, i]    0/1 reward of answer i
  t[q, i]    projection of answer i's score-function gradient s_i = grad log pi(y_i | q)
             onto a probe direction u  (t_i = s_i . u)
  K[q, i, j] Gram matrix s_i . s_j (only needed for cosine)

The leave-one-out (RLOO) gradient is g_hat = (1/G) sum_i A_i s_i with A_i = G/(G-1) (r_i - mean r),
which equals the sample covariance of (r, s). Projected on u:
  dot = g_hat . u = (1/(G-1)) sum_i (r_i - rbar) t_i = lam_hat * delta_hat
  lam_hat   = p_hat (1 - p_hat) G/(G-1)           unbiased estimate of p(1-p)  (learnability)
  delta_hat = mean(t | correct) - mean(t | wrong)  correct-vs-wrong gap along the probe
Given k correct answers, Var(delta_hat) = sigma^2 (1/k + 1/(G-k)), where sigma^2 is the
within-group variance of t, estimated from the same answers (independent of the means).

Noise-aware score "eb" (posterior mean of the true dot g_q . u):
  1. lam_post = E[p(1-p) | k] under a beta-binomial prior fitted to the whole pool.
  2. sigma moderated toward the pool median (d0 prior degrees of freedom).
  3. zeta = delta_hat / sigma (effect size) has known noise variance (1/k + 1/(G-k));
     normal-normal empirical Bayes across prompts shrinks it: zeta_post.
  4. score = lam_post * sigma * zeta_post.
  Prompts with all-equal rewards (zero gradient) get lam_post(k) * median(sigma) * prior mean.
"jk": the simpler idea (jackknife variance of dot, then normal shrinkage of dot). Kept for
comparison; in simulation it ranks WORSE than plain dot because its variance estimate is
noisy and grows with the estimate itself (it penalises the truly best prompts).
"""
import numpy as np


# ---------------------------------------------------------------- small helpers
def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).correlation)


def topk(score, k, rng):
    """Indices of the k largest scores; exact ties broken at random (independent of scale)."""
    s = np.asarray(score, float)
    order = np.lexsort((rng.random(len(s)), -s))
    return order[:k]


def betabin_fit(k, G):
    """Method-of-moments beta prior Beta(a, b) for p from per-prompt counts k out of G."""
    p = np.asarray(k, float) / G
    m, v = p.mean(), p.var()
    m = min(max(m, 1e-3), 1 - 1e-3)
    vp = max((v - m * (1 - m) / G) / (1 - 1 / G), 1e-6)
    s = min(max(m * (1 - m) / vp - 1, 0.05), 1e4)
    return m * s, (1 - m) * s


def lam_post(k, G, a, b):
    """E[p(1-p) | k of G correct] under Beta(a, b)."""
    A, B = a + np.asarray(k, float), b + G - np.asarray(k, float)
    return A * B / ((A + B) * (A + B + 1))


def eb_normal(x, v, iters=200):
    """x_q ~ N(theta_q, v_q), theta_q ~ N(mu, tau2). Fits mu, tau2 (weighted moments,
    fixed point) and returns posterior means, mu, tau2."""
    x, v = np.asarray(x, float), np.asarray(v, float)
    var = float(np.var(x)) + 1e-300
    tau2, mu = max(var - v.mean(), 1e-3 * var), float(x.mean())
    for _ in range(iters):
        w = 1.0 / (tau2 + v)
        mu = float((w * x).sum() / w.sum())
        new = max(float(((w ** 2) * ((x - mu) ** 2 - v)).sum() / (w ** 2).sum()), 1e-3 * var)
        if abs(new - tau2) <= 1e-9 * tau2:
            tau2 = new
            break
        tau2 = new
    return mu + tau2 / (tau2 + v) * (x - mu), mu, tau2


def _dot_from(r, t, keep):
    """RLOO dot for each prompt using only answers where keep is True. r, t, keep: (Q, G)."""
    n = keep.sum(1)
    rb = np.where(n > 0, (r * keep).sum(1) / np.maximum(n, 1), 0.0)
    c = np.where(keep, r - rb[:, None], 0.0) / np.maximum(n - 1, 1)[:, None]
    return (c * t).sum(1), c


# ---------------------------------------------------------------- per-candidate scores
def candidate_stats(r, t, K=None, unorm=None, d0=None, lam_prior=None):
    """All scores for one set of answers. r, t: (Q, G); K: (Q, G, G) or None; unorm = |u|.
    Returns a dict of (Q,) arrays: k, p, learn, dot, norm, cos, z, na (noise-aware 'eb'), jk,
    lam_post, sigma, delta, and fitted prior values (mu_zeta, tau2_zeta, mu_dot_jk, tau2_dot_jk, a, b)."""
    r = np.asarray(r, float); t = np.nan_to_num(np.asarray(t, float))
    Q, G = r.shape
    k = r.sum(1)
    elig = (k > 0) & (k < G)
    out = dict(k=k, p=k / G, learn=(k / G) * (1 - k / G))
    allk = np.ones_like(r, bool)
    dot, c = _dot_from(r, t, allk)
    dot = np.where(elig, dot, 0.0)
    out["dot"] = dot
    if K is not None:
        K = np.asarray(K, float)
        n2 = np.einsum("qi,qij,qj->q", c, K, c)
        norm = np.sqrt(np.clip(n2, 0, None))
        out["norm"] = np.where(elig, norm, 0.0)
        out["cos"] = np.where(elig & (norm > 0), dot / (norm * (unorm or 1.0) + 1e-300), 0.0)
    # ---- factored noise-aware score
    k1 = np.maximum(k, 1); k0 = np.maximum(G - k, 1)
    m1 = np.where(r == 1, t, 0).sum(1) / k1
    m0 = np.where(r == 0, t, 0).sum(1) / k0
    delta = np.where(elig, m1 - m0, 0.0)
    ss = np.where(r == 1, (t - m1[:, None]) ** 2, (t - m0[:, None]) ** 2).sum(1)
    df = G - 2
    s2 = np.where(elig, ss / max(df, 1), np.nan)
    a, b = lam_prior if lam_prior is not None else betabin_fit(k, G)
    lp = lam_post(k, G, a, b)
    out.update(delta=delta, lam_post=lp, beta_a=a, beta_b=b)
    if d0 is None:
        d0 = max(df, 2)
    if df <= 0:                                        # G = 2: no within-group spread; use the plain variance of t
        s2 = np.where(elig, t.var(1, ddof=1), np.nan)
    if elig.sum() >= 5:
        s0 = float(np.nanmedian(s2[elig]))
        dfe = max(df, 1)
        s2m = (d0 * s0 + dfe * np.nan_to_num(s2, nan=s0)) / (d0 + dfe)
        sig = np.sqrt(np.maximum(s2m, 1e-300))
        nu = max(d0 + df, 3)
        vz = (1.0 / k1 + 1.0 / k0) * nu / (nu - 2)
        zeta = np.where(elig, delta / sig, 0.0)
        zpost, mu_z, tau2_z = eb_normal(zeta[elig], vz[elig])
        na = np.zeros(Q)
        na[elig] = lp[elig] * sig[elig] * zpost
        sig_med = float(np.median(sig[elig]))
        na[~elig] = lp[~elig] * sig_med * mu_z
        out.update(na=na, sigma=np.where(elig, sig, sig_med), z=np.where(elig, zeta / np.sqrt(vz), 0.0),
                   mu_zeta=mu_z, tau2_zeta=tau2_z, shrink_mean=float(np.mean(vz[elig] / (tau2_z + vz[elig]))))
        # ---- jackknife version (for comparison)
        dl = np.zeros((Q, G))
        for i in range(G):
            keep = allk.copy(); keep[:, i] = False
            d_i, _ = _dot_from(r, t, keep)
            rk = (r * keep).sum(1)
            dl[:, i] = np.where((rk > 0) & (rk < G - 1), d_i, 0.0)
        vjk = (G - 1) / G * ((dl - dl.mean(1, keepdims=True)) ** 2).sum(1)
        vjk = np.maximum(vjk, 1e-12 * (np.var(dot[elig]) + 1e-300))
        jpost, mu_j, tau2_j = eb_normal(dot[elig], vjk[elig])
        jk = np.zeros(Q); jk[elig] = jpost
        out.update(jk=jk, var_jk=np.where(elig, vjk, 0.0), mu_dot_jk=mu_j, tau2_dot_jk=tau2_j)
    else:                                              # too few prompts with signal to fit a prior
        out.update(na=dot.copy(), jk=dot.copy(), sigma=np.zeros(Q), z=np.zeros(Q), mu_zeta=float("nan"),
                   tau2_zeta=float("nan"), shrink_mean=float("nan"), var_jk=np.zeros(Q),
                   mu_dot_jk=float("nan"), tau2_dot_jk=float("nan"))
    return out


# ---------------------------------------------------------------- split-half judge
RULES = ["random", "learn", "cos", "dot", "na", "jk"]


def judge(r, T, K, unorms, domain, fracs=(0.05, 0.15), seed=0):
    """Split each candidate's G answers into halves A, B and the probe into halves 1, 2.
    Select top-k with one half (and probe half 1), then measure the selected prompts with the
    OTHER half's dot score, which is an unbiased estimate of their true alignment.
      'ind'  : evaluate with the other answers AND the other probe half (candidate + probe noise)
      'same' : evaluate with the other answers and the same probe half (candidate noise only)
    Value = selection differential: (mean eval-dot of selected - pool mean) / pool sd. Random = 0.
    T: (Q, G, P) projections, T[..., 1] and T[..., 2] are probe halves 1, 2; unorms their norms.
    Returns a flat JSON-able dict."""
    r = np.asarray(r, float)
    Q, G = r.shape
    h = G // 2
    if h < 2:
        return {}
    rng = np.random.default_rng(seed)
    halves = dict(A=np.arange(0, h), B=np.arange(h, 2 * h))
    st = {}
    for hn, idx in halves.items():
        rr = r[:, idx]
        for j in (1, 2):
            KK = K[:, idx][:, :, idx] if K is not None else None
            st[(hn, j)] = candidate_stats(rr, T[:, idx, j], KK, unorms[j])
    rand = rng.random(Q)
    out = {}
    domain = np.asarray(domain)
    doms = sorted(set(domain.tolist()))
    for label, combos in dict(ind=[("A", 1, "B", 2), ("B", 2, "A", 1)],
                              same=[("A", 1, "B", 1), ("B", 1, "A", 1)]).items():
        for frac in fracs:
            kk = max(1, int(round(frac * Q)))
            for rule in RULES:
                vals, ps, dshare = [], [], {d: [] for d in doms}
                for sh, sp, eh, ep in combos:
                    ev = st[(eh, ep)]["dot"]
                    sd = ev.std() + 1e-300
                    sc = rand if rule == "random" else st[(sh, sp)][rule]
                    sel = topk(sc, kk, rng)
                    vals.append((ev[sel].mean() - ev.mean()) / sd)
                    ps.append(st[(eh, ep)]["p"][sel].mean())
                    for d in doms:
                        dshare[d].append(float(np.mean(domain[sel] == d)))
                key = f"{label}_top{frac}_{rule}"
                out[key] = float(np.mean(vals))
                if label == "ind":
                    out[f"p_top{frac}_{rule}"] = float(np.mean(ps))
                    if len(doms) > 1:
                        out[f"dom_top{frac}_{rule}"] = {d: float(np.mean(v)) for d, v in dshare.items()}
    # split-half reliability of each score (Spearman between halves), and Spearman-Brown for full G
    for rule in RULES[1:]:
        for lab, (a, b) in dict(same=(("A", 1), ("B", 1)), ind=(("A", 1), ("B", 2))).items():
            rho = spearman(st[a][rule], st[b][rule])
            out[f"rel_{lab}_{rule}"] = rho
            out[f"rel_{lab}_{rule}_fullG"] = 2 * rho / (1 + rho) if rho == rho and rho > -1 else float("nan")
    out["halfG"] = h
    return out


def auc(score, pos):
    """P(score of a random positive > score of a random negative), ties count 1/2 (Mann-Whitney).
    nan if one class is empty."""
    from scipy.stats import rankdata
    s, pos = np.asarray(score, float), np.asarray(pos, bool)
    n1, n0 = pos.sum(), (~pos).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def icc_two(a, b):
    """ICC(1) from two independent measurements per item: share of score variance that is
    between items (1 = the ranking is fully determined by the item, 0 = pure sampling noise)."""
    x = np.stack([np.asarray(a, float), np.asarray(b, float)], 1)
    n = len(x)
    if n < 3:
        return float("nan")
    gm = x.mean()
    msb = 2 * ((x.mean(1) - gm) ** 2).sum() / (n - 1)
    msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / n
    return float((msb - msw) / (msb + msw)) if msb + msw > 0 else float("nan")
