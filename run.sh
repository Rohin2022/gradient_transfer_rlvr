#!/bin/bash
# Usage: bash run.sh EXP NODE_ID N_NODES [extra args, e.g. --seeds 0,1,2 or --full]
# EXP = sft | rlvr | groupsize | mixed | mathonly | evalcurve.  Runs in the background; log in logs/EXP_nodeID.log
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export VLLM_USE_FLASHINFER_SAMPLER=0
# FlashAttention needs an A100/H100; on a T4 run with NO_FA=1 bash run.sh ...
[ -z "$NO_FA" ] && export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
cd "$(dirname "$0")"
if [ "$1" = "report" ]; then shift; python report.py "$@"; exit; fi
if [ "$1" = "evalfull" ]; then shift; python -u evalfull.py "$@"; exit; fi
if [ "$1" = "dreport" ]; then shift; python report_domains.py "$@"; exit; fi      # domain sweep report
if [ "$1" = "datacheck" ]; then shift; python -u run.py datacheck "$@"; exit; fi  # domain sweep data + checker test
if [ "$1" = "plan" ]; then shift; python -u run.py "$@" --list; exit; fi          # e.g. bash run.sh plan mixed 0 4 --full
mkdir -p logs
LOG=logs/$1_node$2_$(date +%Y%m%d_%H%M%S).log
nohup python -u run.py "$@" > "$LOG" 2>&1 &
sleep 3
echo "started $1 node $2 of $3 (pid $!)"; cat "$LOG"   # prints the path of the run log inside its results folder
