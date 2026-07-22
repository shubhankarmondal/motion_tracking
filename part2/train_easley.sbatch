#!/bin/bash
#SBATCH --job-name=g1-force
#SBATCH --partition=h100
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=36:00:00
#SBATCH --output=%x-%j.out
#
# Part-2 training on Easley — single node, 2x H100 (~20h full 3-stage pipeline).
# Submit from the repo root:   sbatch part2/train_easley.sbatch
# Do the PLANAR run first (FORCE_MODE=planar), then copy this file, set FORCE_MODE=vertical
# and SUFFIX=vertical_v1 for the matched control.
#
# QUICK VALIDATION before the 20h run (interactive, ~10 min) — confirms it trains + W&B works:
#   srun --partition=h100 --gres=gpu:2 --cpus-per-task=8 --time=00:30:00 --pty bash
#   module load cuda/12.8.0-dh6b; source $HOME/.local/bin/env
#   MEMPATH=$PWD/dataset uv run torchrun --nproc_per_node=2 scripts/train.py \
#       task=G1/G1_tracking +exp=train task.num_envs=1024 total_frames=2000000 \
#       save_interval=-1 wandb.id=validate_planar
#   # if that logs to W&B online and finishes, the compute node has internet -> submit the full job.

# ------- EDIT THESE -------
PROJECT="seahorse-multiplylabs/gentle_humanoid"   # <wandb_entity>/<project> you log to (check: wandb whoami)
FORCE_MODE="planar"                                # "planar" (Part 2) | "vertical" (control)
SUFFIX="planar_v1"                                 # unique tag per run (e.g. vertical_v1)
# --------------------------

module purge
module load cuda/12.8.0-dh6b
source "$HOME/.local/bin/env" 2>/dev/null || true   # put uv on PATH
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MEMPATH="$PWD/dataset"
# If the compute node has NO internet (validation above failed to reach W&B), uncomment:
# export WANDB_MODE=offline    # then `wandb sync` from the login node afterwards; NOTE: adapt/finetune
#                              # then cannot fetch ckpts by "run:" -> ask Claude for local-ckpt chaining.

NPROC=$(nvidia-smi -L | wc -l)
echo "node=$(hostname) GPUs=$NPROC force_mode=$FORCE_MODE suffix=$SUFFIX project=$PROJECT"
nvidia-smi -L

ID_TRAIN="track_train_${SUFFIX}"; ID_ADAPT="track_adapt_${SUFFIX}"; ID_FINE="track_finetune_${SUFFIX}"
OV="task.command.force_mode=${FORCE_MODE}"
run() { echo ">>> uv run torchrun --nproc_per_node=$NPROC scripts/train.py $*"; \
        uv run torchrun --nproc_per_node="$NPROC" scripts/train.py "$@"; }

run task=G1/G1_tracking +exp=train    "$OV" wandb.id="$ID_TRAIN"
run task=G1/G1_tracking +exp=adapt    "$OV" checkpoint_path="run:${PROJECT}/${ID_TRAIN}" wandb.id="$ID_ADAPT"
run task=G1/G1_tracking +exp=finetune "$OV" checkpoint_path="run:${PROJECT}/${ID_ADAPT}" wandb.id="$ID_FINE"
echo "DONE: ${FORCE_MODE} pipeline (${SUFFIX})"
