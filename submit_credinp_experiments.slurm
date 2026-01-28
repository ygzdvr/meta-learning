#!/bin/bash
# =============================================================================
# SLURM submission script for Cred-INP experiments (sequential)
# =============================================================================
#
# Usage:
#   sbatch submit_credinp_experiments.slurm                     # Full suite
#   sbatch --export=MODE=quick submit_credinp_experiments.slurm # Quick sanity check
#
# =============================================================================

#SBATCH --job-name=credinp
#SBATCH --output=logs/slurm_%j.out
#SBATCH --error=logs/slurm_%j.err
#SBATCH --time=72:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mail-type=END,FAIL

# Create logs directory
mkdir -p logs

# Load environment
source ~/.bashrc
conda activate inps

# Navigate to project directory
cd /scratch/gpfs/EHAZAN/hd0216/informed-meta-learning

# Build command
CMD="./run_credinp_experiments.sh"

if [[ "$MODE" == "quick" ]]; then
    CMD="$CMD --quick"
fi

echo "Running: $CMD"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
echo "========================================"

$CMD

echo "========================================"
echo "Job completed at $(date)"
