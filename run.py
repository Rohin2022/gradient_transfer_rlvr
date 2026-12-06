"""Run one slice of an experiment without a notebook.
Usage: python run.py EXP NODE_ID N_NODES [--full] [--seeds 0,1,2]
EXP is sft, rlvr or groupsize. FAST settings unless --full. Finished jobs are skipped.

Domain sweep (results in results_domains/ unless --out is given):
  python run.py mixed    NODE_ID N_NODES --full [--seeds 0,1,2] [--tiers 1,2] [--arms CELL,CELL] [--list]
  python run.py mathonly NODE_ID N_NODES --full ...      (same arms on the MATH-only pool)
  python run.py datacheck                                 (build both pools, test every reward checker)
  python run.py evalcurve NODE_ID N_NODES --dirs "results/rlvr_nogsm_probe512xdef_node*"
  python run.py mathfrac NODE_ID N_NODES --full --needle countdown --fracs 0.12 --distractors math ...
        (GradAlign-style setups: --corrupt 0.5 for coin-flip rewards, --temp 0.7 --top_p 0.95,
         --loss_agg tok, --max_new, --model, --top_frac)
  --smoke runs the domain sweep with a tiny random model on made-up data on the CPU."""
import argparse
import os



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["sft", "rlvr", "groupsize", "mixed", "mathonly", "mathfrac", "datacheck", "evalcurve"])
    ap.add_argument("node_id", type=int, nargs="?", default=0)
    ap.add_argument("n_nodes", type=int, nargs="?", default=1)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tiers", default="1,2", help="domain sweep: arm tiers to run (1 core, 2 knobs, 3 top-5%%)")
    ap.add_argument("--arms", default="", help="domain sweep: only these cells (names as printed by --list)")
    ap.add_argument("--list", action="store_true", help="domain sweep: print arms, budgets and node assignment, then exit")
    ap.add_argument("--smoke", action="store_true", help="domain sweep: tiny random model, made-up data, CPU")
    ap.add_argument("--mix", default="", help="mixed pool weights, e.g. math:0.3,svamp:0.2,countdown:0.15,knights:0.15,arc:0.2")
    ap.add_argument("--no_rescore_ckpt", action="store_true", help="domain sweep: skip the full checkpoint before each rescore")
    ap.add_argument("--fracs", default="0,0.1,0.25,0.5,1", help="mathfrac: MATH shares of the pool")
    ap.add_argument("--distractors", default="arc", help="mathfrac: distractor domains (e.g. arc or arc,knights)")
    ap.add_argument("--eqc", action="store_true", help="mathfrac: add the equal-compute random arm")
    ap.add_argument("--na", action="store_true", help="mathfrac: add the noise-aware gradient arm")
    ap.add_argument("--no_screen", action="store_true", help="mathfrac: skip the no-training screen job")
    ap.add_argument("--screen_candG", type=int, default=16, help="mathfrac: answers per candidate in the screen "
                    "(AUC/ICC are also reported for every halving down to 4)")
    ap.add_argument("--candG", type=int, default=8, help="mathfrac: answers per candidate when rescoring in training")
    ap.add_argument("--screen_only", action="store_true", help="mathfrac: run only the no-training screen job(s)")
    ap.add_argument("--needle", default="math", choices=["math", "gsm8k", "countdown"],
                    help="mathfrac: the relevant domain mixed into the distractors (gsm8k = GSM8K train outside the probe; "
                         "countdown = Countdown puzzles, and the probe and main test become Countdown too)")
    # GradAlign-style knobs (mathfrac); each one is added to the job and folder names when set
    ap.add_argument("--corrupt", type=float, default=0.0, help="mathfrac: share of the pool with coin-flip rewards")
    ap.add_argument("--temp", type=float, default=1.0, help="mathfrac: sampling temperature (GradAlign 0.7)")
    ap.add_argument("--top_p", type=float, default=1.0, help="mathfrac: sampling top-p (GradAlign 0.95)")
    ap.add_argument("--loss_agg", default="sum", choices=["sum", "tok"],
                    help="mathfrac: log-prob summed over tokens (sum) or per-token mean per answer (tok, GradAlign-like)")
    ap.add_argument("--max_new", type=int, default=0, help="mathfrac: max answer tokens (default 400)")
    ap.add_argument("--model", default="", help="mathfrac: base model (default Qwen/Qwen2.5-0.5B-Instruct)")
    ap.add_argument("--top_frac", type=float, default=0.0, help="mathfrac: share kept by selection (default 0.15)")
    ap.add_argument("--dirs", default="", help="evalcurve: comma-separated globs of results folders")
    ap.add_argument("--pool_gsm", type=float, default=None, help="share of GSM8K train prompts in the RL pool (0 = MATH only)")
    ap.add_argument("--pool_size", type=int, default=0)
    ap.add_argument("--steps", type=int, default=0, help="override training steps; results go to a separate folder")
    ap.add_argument("--probe_size", type=int, default=0, help="override probe questions; results go to a separate folder")
    ap.add_argument("--probeG", type=int, default=0, help="override answers per probe question (grad jobs)")
    a = ap.parse_args()
    FAST = not a.full
    SEEDS = [int(s) for s in a.seeds.split(",")]
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if a.exp in ("mixed", "mathonly", "mathfrac", "datacheck", "evalcurve"):
        return domain_sweep(a, SEEDS)
    a.out = a.out or "results"
    from p6 import jobs, run_sft, run_rlvr, reliability  # noqa: E402

    tag = f"_s{a.steps}" if a.steps else ("_fast" if FAST else "")
    if a.pool_gsm is not None:
        tag = ("_nogsm" if a.pool_gsm == 0 else f"_gsm{a.pool_gsm}") + tag
    if a.pool_size:
        tag = f"_pool{a.pool_size}" + tag
    if a.probe_size or a.probeG:
        tag = f"_probe{a.probe_size or 'def'}x{a.probeG or 'def'}" + tag
    out = os.path.join(a.out, a.exp + tag + f"_node{a.node_id}")
    import sys, time
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, time.strftime("run_%Y%m%d_%H%M%S.log"))
    print("log:", log, flush=True)
    f = open(log, "a")
    os.dup2(f.fileno(), 1); os.dup2(f.fileno(), 2)        # all output (vLLM's too) goes to the run's own folder
    sys.stdout = os.fdopen(1, "w", buffering=1); sys.stderr = os.fdopen(2, "w", buffering=1)

    if a.exp == "sft":
        base = dict(steps=60, pool_size=500, probe_size=32, test_size=500, eval_max_new=300) if FAST else {}
        depths, rs = ([2, None], [10, 30]) if FAST else ([2, 6, None], [10, 30, 75])
        cells = [dict(base, method="random")] + [dict(base, method="grad", depth=d, R=r) for d in depths for r in rs]
        fn, name = run_sft.run, lambda j: run_sft.job_name(dict(run_sft.SFT_DEFAULTS, **j))
        all_jobs = jobs.expand(cells, SEEDS)
    else:
        base = dict(steps=30, pool_size=256, probe_size=32, test_size=500, max_new=320, eval_max_new=400) if FAST \
            else dict(steps=60)
        if a.exp == "rlvr":
            g = dict(base, method="grad", depth=None, R=10, candG=8, probeG=16, probe_ema=0.5)
            cells = [dict(base, method="random"), dict(base, method="learn", R=10, candG=8, top_frac=0.15),
                     dict(g, top_frac=0.15), dict(g, top_frac=0.05)]
            all_jobs = jobs.expand(cells, SEEDS)
        else:
            cells = [dict(base, method="random")] + [dict(base, method="grad", depth=None, R=10, candG=c, probeG=p,
                                                          probe_ema=0.0, top_frac=0.15)
                                                     for c, p in [(4, 64), (8, 32), (11, 8)]]
            all_jobs = [dict(base, kind="reliability", pool_size=160 if FAST else 256)] + jobs.expand(cells, SEEDS)

        def fn(j, o):
            j = dict(j)
            if j.pop("kind", None) == "reliability":
                return reliability.run(j, o)
            return run_rlvr.run(j, o)
        name = lambda j: "reliability" if j.get("kind") else run_rlvr.job_name(dict(run_rlvr.RL_DEFAULTS, **j))

    if a.steps:
        all_jobs = [dict(j, steps=a.steps) for j in all_jobs]
    if a.pool_gsm is not None:
        all_jobs = [dict(j, pool_gsm_frac=a.pool_gsm) for j in all_jobs]
    if a.pool_size:
        all_jobs = [dict(j, pool_size=a.pool_size) for j in all_jobs]
    if a.probe_size:
        all_jobs = [dict(j, probe_size=a.probe_size) for j in all_jobs]
    if a.probeG:
        all_jobs = [dict(j, probeG=a.probeG) if j.get("method") == "grad" else j for j in all_jobs]
    jobs.run_slice(all_jobs, fn, out, a.node_id, a.n_nodes, name_fn=name)


def _redirect(out):
    import sys, time
    os.makedirs(out, exist_ok=True)
    log = os.path.join(out, time.strftime("run_%Y%m%d_%H%M%S.log"))
    print("log:", log, flush=True)
    f = open(log, "a")
    os.dup2(f.fileno(), 1); os.dup2(f.fileno(), 2)
    sys.stdout = os.fdopen(1, "w", buffering=1); sys.stderr = os.fdopen(2, "w", buffering=1)


def domain_sweep(a, SEEDS):
    from p6 import domains as DOM
    mode = "smoke" if a.smoke else ("full" if a.full else "fast")
    if a.exp == "datacheck":
        from p6.sweep_domains import settings
        from p6.run_mixed import MIX_DEFAULTS
        ok = True
        for setup in ("mixed", "math"):
            base, P = settings(mode)
            cfg = dict(MIX_DEFAULTS, **base, setup=setup, probe_size=P["L"], mix=DOM.parse_mix(a.mix))
            ok &= DOM.datacheck(cfg)
        raise SystemExit(0 if ok else 1)
    if a.exp == "evalcurve":
        import glob
        from p6 import run_mixed
        dirs = sorted(d for pat in a.dirs.split(",") if pat for top in glob.glob(pat)
                      for d in glob.glob(os.path.join(top, "*")) if os.path.isdir(d))
        mine = [d for i, d in enumerate(dirs) if i % a.n_nodes == a.node_id]
        print(f"evalcurve node {a.node_id}/{a.n_nodes}: {len(mine)} of {len(dirs)} job folders", flush=True)
        run_mixed.evalcurve(mine)
        return
    from p6 import jobs, sweep_domains as SW, run_mixed
    setup = "math" if a.exp == "mathonly" else "mixed"
    tiers = tuple(int(t) for t in a.tiers.split(","))
    if a.exp == "mathfrac":
        fracs = tuple(float(f) for f in a.fracs.split(","))
        dis = tuple(a.distractors.split(","))
        for d in dis:
            assert d in DOM.DOMAINS and d != a.needle, f"distractor {d} must be a domain other than the needle"
        over = dict(corrupt=a.corrupt, temperature=a.temp, top_p=a.top_p, loss_agg=a.loss_agg)
        if a.max_new:
            over["max_new"] = a.max_new
            over["eval_max_new"] = max(a.max_new, 512)
        if a.model:
            over["model"] = a.model
        if a.top_frac:
            over["top_frac"] = a.top_frac
        cells, budgets = SW.mathfrac_arms(mode, fracs, dis, a.eqc, a.na, not a.no_screen, a.needle, a.screen_only, a.screen_candG,
                                          a.candG, a.probe_size or None, over=over)
    else:
        cells, budgets = SW.arms(mode, tiers, setup)
    for c in cells:
        if a.exp == "mixed":
            c["mix"] = DOM.parse_mix(a.mix)
        if a.no_rescore_ckpt:
            c["rescore_ckpt"] = False
    all_jobs = [j for j in jobs.expand(cells, SEEDS) if not (j.get("screen_only_seed0") and j["seed"] != SEEDS[0])]
    cellname = lambda j: run_mixed.job_name(dict(run_mixed.MIX_DEFAULTS, **j)).rsplit("_s", 1)[0]
    if a.arms:
        want = set(a.arms.split(","))
        unknown = want - {cellname(j) for j in all_jobs}
        assert not unknown, f"unknown arms {unknown}; see --list"
        all_jobs = [j for j in all_jobs if cellname(j) in want]
    mine, loads = jobs.balanced_slice(all_jobs, SW.est_cost, a.node_id, a.n_nodes)
    tag = {"full": "", "fast": "_fast", "smoke": "_smoke"}[mode]
    if a.exp == "mathfrac" and a.distractors != "arc":
        tag = "_" + a.distractors.replace(",", "+") + tag
    if a.exp == "mathfrac" and a.needle != "math":
        tag = f"_needle-{a.needle}" + tag
    if a.exp == "mathfrac":
        tag = SW.gradalign_tag(dict(corrupt=a.corrupt, temperature=a.temp, top_p=a.top_p, loss_agg=a.loss_agg,
                                    max_new=a.max_new, model=a.model, top_frac=a.top_frac)) + tag
    if a.mix and a.exp == "mixed":
        tag = "_mix" + a.mix.replace(":", "").replace(",", "_").replace(".", "") + tag
    out = os.path.join(a.out or "results_domains", a.exp + tag + f"_node{a.node_id}")
    if a.list:
        print(f"{a.exp} ({mode}), tiers {tiers}: {len(all_jobs)} jobs over {a.n_nodes} nodes -> {out}")
        print("planned answers (training + selection), per job:")
        for k, v in budgets.items():
            print(f"  {k:55s} {v:8d}")
        print("relative load per node:", [round(x / max(loads), 2) for x in loads])
        for n in range(a.n_nodes):
            m_, _ = jobs.balanced_slice(all_jobs, SW.est_cost, n, a.n_nodes)
            print(f"node {n}:", ", ".join(run_mixed.job_name(dict(run_mixed.MIX_DEFAULTS, **j)) for j in m_))
        return
    _redirect(out)
    from p6.common import write_json
    write_json(os.path.join(out, "sweep_plan.json"), dict(exp=a.exp, mode=mode, tiers=tiers, seeds=SEEDS,
                                                          budgets=budgets, node=a.node_id, n_nodes=a.n_nodes,
                                                          jobs=[run_mixed.job_name(dict(run_mixed.MIX_DEFAULTS, **j)) for j in mine]))
    jobs.run_slice(mine, run_mixed.run, out, 0, 1, name_fn=lambda j: run_mixed.job_name(dict(run_mixed.MIX_DEFAULTS, **j)))


# vLLM starts its engine with 'spawn', which re-imports this file: the guard stops it from running again.
if __name__ == "__main__":
    main()
