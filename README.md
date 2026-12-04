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
