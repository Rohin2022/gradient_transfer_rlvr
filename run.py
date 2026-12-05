"""Run one slice of an experiment without a notebook.
Usage: python run.py EXP NODE_ID N_NODES [--full] [--seeds 0,1,2]
EXP is sft, rlvr or groupsize. FAST settings unless --full. Finished jobs are skipped."""
import argparse
import os



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["sft", "rlvr", "groupsize"])
    ap.add_argument("node_id", type=int)
    ap.add_argument("n_nodes", type=int)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--out", default="results")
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


# vLLM starts its engine with 'spawn', which re-imports this file: the guard stops it from running again.
if __name__ == "__main__":
    main()
