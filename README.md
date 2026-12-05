# Gradient-based selection experiments (fresh run, Dec 2026)

Three notebooks share one small package, `p6/`. Fastest way to run: `bash run.sh rlvr|sft|groupsize NODE_ID N_NODES` (FAST settings, background, log in `logs/`). Clone the repo (or unzip), open a notebook from the top folder, set `NODE_ID` / `N_NODES` in its first code cell, and run all cells.

| notebook | question | jobs |
|---|---|---|
| `1_sft_depth_vs_rescore.ipynb` | SFT: backprop depth d vs rescore interval R, at measured scoring cost | 10 cells x 3 seeds = 30 |
| `2_rlvr_beat_random.ipynb` | RLVR: pure gradient selection (top 15% and top 5%) vs random and learnability p(1-p) | 4 cells x 3 seeds = 12 |
| `3_rlvr_group_sizes.ipynb` | RLVR: answers per candidate vs per probe (reliability, then training at equal budget) | 1 + 4 cells x 3 seeds = 13 |

All evaluation is greedy on the full GSM8K test set (1,319 questions). Pools and probes come only from GSM8K / MATH / Alpaca train splits, and every run checks that no question is also in the test set.

## Suggested plan for 4 H100 + 4 T4 machines

| machine | notebook | settings |
|---|---|---|
| H100 #1 | 2 (beat random) | `NODE_ID = 0`, `N_NODES = 2` |
| H100 #2 | 2 (beat random) | `NODE_ID = 1`, `N_NODES = 2` |
| H100 #3 | 3 (group sizes) | `NODE_ID = 0`, `N_NODES = 2` (runs the reliability part first) |
| H100 #4 | 3 (group sizes) | `NODE_ID = 1`, `N_NODES = 2` |
| T4 #1 to #4 | 1 (SFT) | `NODE_ID = 0..3`, `N_NODES = 4` (with more T4s, raise `N_NODES`) |

Each machine writes to its own folder (`results/<name>_node<ID>`). For the merge, copy the folders to one place and list them in `RESULT_DIRS` in the last section of the notebook. The merge cells work on partial results.

`SMOKE_TEST = True` runs a tiny random model on made-up data on the CPU in a few minutes. Use it to check an environment before a long run.

## Resuming

Run all cells again with the same settings. Finished jobs (with `summary.json`) are skipped; an interrupted job resumes from `ckpt.pt`. A job that crashes is logged in `FAILED.txt` and the node moves on; rerunning retries it.

## Package

- `p6/common.py`: model + LoRA loading, depth control (gradients only in the top d blocks), checkpoints, logging.
- `p6/data.py`: GSM8K, MATH (numeric answers), Alpaca; probe / pool / test sets; overlap check.
- `p6/gen.py`: prompts, answer extraction and the 0/1 reward, batched generation (vLLM with automatic fallback to Hugging Face), GSM8K accuracy.
- `p6/rl.py`: leave-one-out advantages, policy-gradient backward, probe and candidate gradient scores, learnability, embedding baseline, RLOO training step.
- `p6/sft.py`: response-only loss, loss-gradient scores, SFT step.
- `p6/run_rlvr.py`, `p6/run_sft.py`: one training job each (with resume). `p6/reliability.py`: score agreement vs group sizes.
- `p6/jobs.py`: split a sweep across machines, merge, mean +/- SE tables, paired per-question test against random. `p6/report.py`: figures.

## Presentation figures

`python figures/make_figures.py` reads `results/*` and writes every slide figure (PNG, 200 dpi) plus `figures_summary.txt` to `figures/out/`. Options: `--results "dir/*"`, `--out DIR`, `--include-learnability` (off by default), `--snapshot figures/snapshot_2026-12-04.txt` (plot from a saved `run.sh report` printout). After `bash run.sh evalfull`, `python figures/make_figures.py --full` makes the same figures from the full 1,319-question scores in `figures/out_full/` (jobs without `summary_full.json` are left out and listed). Dataset statistics need GSM8K/Alpaca text: Hugging Face `datasets` if available, otherwise the public GitHub copies.

## Domain sweep: mixed-domain pools, probe sizes, equal compute, noise-aware scoring

`bash run.sh mixed NODE_ID N_NODES --full --seeds 0,1,2` (5-domain pool) and `bash run.sh mathonly ...` (the same arms on the MATH-only pool) write to `results_domains/<exp>_node<ID>/`. Probe and test are GSM8K train / test as before.

- **Pool (mixed, 512 prompts):** MATH 30% (a subset of the MATH-only pool), SVAMP 20%, Countdown 15% (generated), Knights and Knaves 15% (generated, unique solution), ARC-Easy/Challenge 20%. Change with `--mix math:0.3,svamp:0.2,...` (its own folder). Every reward is checked by code (`p6/domains.py`).
- **Arms** (`p6/sweep_domains.py`, see them with `bash run.sh plan mixed 0 4 --full --seeds 0,1,2`). Tier 1: random, learnability p(1-p), gradient cosine with probe 128 and 512 questions, noise-aware gradient (`eb`) with probe 512, and `random_eqc`: random trained until it has generated as many answers as the most expensive arm, evaluated exactly at every arm's matched budget. Tier 2: probe 32, noise-aware with probe 128, plain dot with probe 512, probe 512 x 4 answers (same probe answers as 128 x 16). Tier 3 (`--tiers 1,2,3`): top 5% versions. `--arms A,B` runs only some cells.
- **Compute** is counted per category (training, candidate scoring, probe, evaluation): answers, generated and prompt tokens, backward sequences and tokens, seconds, and a FLOP estimate. Every metrics/eval line carries the running totals.
- **Logging** per job: `evals.jsonl` (GSM8K + held-out accuracy per domain every 15 steps), `eval_correct/`, `selection.jsonl` (per-domain shares, p, lengths, truncation, score quantiles, consistency, what other rules would pick), `judge.jsonl` (split-half comparison of all scoring rules), `scores_step*.npz` (per-answer rewards, lengths, probe projections and Gram matrices: any score can be recomputed offline), `probe_step*.pt`, checkpoints before every rescore, LoRA snapshots. Module docstring of `p6/run_mixed.py` lists everything.
- **Noise-aware score** (`p6/scoring.py`): the dot score factors as learnability x correct-vs-wrong gap along the probe. `eb` shrinks the gap with empirical Bayes using its known noise level and multiplies by a shrunk learnability. Prompts with all-equal rewards get a small prior-based score instead of exactly 0. `jk` (jackknife variance, then shrinkage of the dot) is available for comparison but ranks worse in simulation.
- `bash run.sh datacheck` builds both pools and tests every checker (CPU, a minute). `bash run.sh dreport` prints the report (works on partial results). `bash run.sh evalcurve N K --dirs "results/rlvr_nogsm_probe512xdef_node*"` adds eval curves and per-domain accuracy to older runs from their LoRA snapshots. `--smoke` runs any of this with a tiny random model on the CPU.
- **MATH-share dose-response:** `bash run.sh mathfrac N K --full --seeds 0,1,2 --fracs 0,0.1,0.25,0.5,1 --distractors arc` builds pools of MATH (share f) plus distractors and runs, per share, a no-training screen (AUC of each score for MATH vs distractor, split-half ICC, MATH share of the top 5/15/30%) and random, learnability and gradient (probe 512) at the same steps. `--na` adds the noise-aware arm, `--eqc` the equal-compute random arm. The MATH share of every selection and its AUC are in `selection.jsonl`.
