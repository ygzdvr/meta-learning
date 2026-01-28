#!/bin/bash

#SBATCH --job-name=run
#SBATCH --output=logs/run%j.log
#SBATCH --error=logs/run%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --partition=pli
#SBATCH --account=spectralssmtorch
#SBATCH --qos=low
#SBATCH --gres=gpu:1
#SBATCH --mail-type=ALL
#SBATCH --mail-user=hd0216@princeton.edu

# ==================== Debugging / CUDA flags ====================
export PYTHONFAULTHANDLER=1

# ==================== Environment setup ====================

module purge
module load anaconda3/2024.10
module load cudatoolkit/12.6
module load gcc/11
module load proxy/default

# Set repository root (directory where this script lives)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Create cache directory
mkdir -p "$REPO_ROOT/.cache"

# Conda cache
export CONDA_PKGS_DIRS="$REPO_ROOT/.cache/conda/pkgs"
export CONDA_ENVS_PATH="$REPO_ROOT/.cache/conda/envs"
mkdir -p "$CONDA_PKGS_DIRS"
mkdir -p "$CONDA_ENVS_PATH"

# Pip cache
export PIP_CACHE_DIR="$REPO_ROOT/.cache/pip"
mkdir -p "$PIP_CACHE_DIR"

# HuggingFace cache (for RoBERTa model downloads)
export HF_HOME="$REPO_ROOT/.cache/huggingface"
export TRANSFORMERS_CACHE="$REPO_ROOT/.cache/huggingface/transformers"
export HF_DATASETS_CACHE="$REPO_ROOT/.cache/huggingface/datasets"
mkdir -p "$HF_HOME"
mkdir -p "$TRANSFORMERS_CACHE"
mkdir -p "$HF_DATASETS_CACHE"

# Torch cache (for model weights)
export TORCH_HOME="$REPO_ROOT/.cache/torch"
mkdir -p "$TORCH_HOME"

# General XDG cache
export XDG_CACHE_HOME="$REPO_ROOT/.cache/xdg"
mkdir -p "$XDG_CACHE_HOME"

# Wandb cache
export WANDB_DIR="$REPO_ROOT/.cache/wandb"
export WANDB_CACHE_DIR="$REPO_ROOT/.cache/wandb"
mkdir -p "$WANDB_DIR"

echo "Loaded modules:"
module list
echo ""
echo "Cache directories set to: $REPO_ROOT/.cache/"


# Create logs directory if it doesn't exist
mkdir -p logs

# Print GPU information
echo "==================== GPU Information ===================="
nvidia-smi
echo "========================================================="

# Print job information
echo "==================== Job Information ===================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node(s): $SLURM_JOB_NODELIST"
echo "Number of nodes: $SLURM_JOB_NUM_NODES"
echo "Number of tasks: $SLURM_NTASKS"
echo "Number of GPUs: $SLURM_GPUS_ON_NODE"
echo "Start time: $(date)"
echo "Working directory: $(pwd)"
echo "========================================================="

echo "================ Environment Information ================"
conda activate inps
echo "========================================================="

echo "========================================================="
echo "Starting corrupted sinusoids experiments..."
echo "========================================================="

COMMON_ARGS="--dataset corrupted-sinusoids \
    --num-targets 100 \
    --batch-size 64 \
    --hidden-dim 128 \
    --x-transf-dim 128 \
    --train-num-z-samples 1 \
    --test-num-z-samples 32 \
    --lr 1e-3 \
    --beta 1 \
    --num-epochs 1000 \
    --noise 0.2 \
    --min-num-context 0 \
    --max-num-context 10 \
    --text-encoder set \
    --knowledge-merge sum \
    --knowledge-dim 128 \
    --train-size 1000 \
    --val-size 2000 \
    --knowledge-dropout 0.0"

PROJECT_NAME="corrupted-sinusoids-experiments"

# Experiment 1: NP clean-only (p_corrupt_train=0.0)
echo "Running Experiment 1: NP clean-only"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge False \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

# Experiment 2: INP clean-only
echo "Running Experiment 2: INP clean-only"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

# Experiment 3: Cred-INP clean-only
echo "Running Experiment 3: Cred-INP clean-only"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --use-credibility \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

# Experiment 4: NP mixed (p_corrupt_train=0.3)
echo "Running Experiment 4: NP mixed"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge False \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

# Experiment 5: INP mixed
echo "Running Experiment 5: INP mixed"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

# Experiment 6: Cred-INP mixed
echo "Running Experiment 6: Cred-INP mixed"
srun python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --use-credibility \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
srun python models/train.py

echo "All experiments completed!"


echo "========================================================="
echo "HRM Sudoku training completed at: $(date)"
echo "========================================================="