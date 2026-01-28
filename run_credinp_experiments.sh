#!/bin/bash
# =============================================================================
# Production experiments for Cred-INP
# =============================================================================

set -e

PROJECT_NAME="credinp-production-v1"
SEEDS=(0 1 2)
P_CORRUPT_LEVELS=(0.0 0.3 0.5)

# Quick mode
if [[ "$1" == "--quick" ]]; then
    SEEDS=(0)
    P_CORRUPT_LEVELS=(0.3)
fi

echo "Project: $PROJECT_NAME"
echo "Seeds: ${SEEDS[*]}"
echo "Corruption levels: ${P_CORRUPT_LEVELS[*]}"
echo "=============================================="

for seed in "${SEEDS[@]}"; do
    for p_corrupt in "${P_CORRUPT_LEVELS[@]}"; do

        # NP
        echo "[$(date)] Running NP, p_corrupt=$p_corrupt, seed=$seed"
        python config.py --project-name $PROJECT_NAME --dataset corrupted-sinusoids --num-targets 100 --batch-size 64 --hidden-dim 128 --x-transf-dim 128 --knowledge-dim 128 --train-num-z-samples 1 --test-num-z-samples 32 --lr 1e-3 --beta 1 --num-epochs 200 --noise 0.2 --min-num-context 0 --max-num-context 10 --text-encoder set --knowledge-merge sum --train-size 5000 --val-size 2000 --knowledge-dropout 0.3 --p-corrupt-val-clean 0.0 --p-corrupt-val-corrupt 1.0 --p-corrupt-train $p_corrupt --seed $seed
        python models/train.py

        # INP
        echo "[$(date)] Running INP, p_corrupt=$p_corrupt, seed=$seed"
        python config.py --project-name $PROJECT_NAME --dataset corrupted-sinusoids --num-targets 100 --batch-size 64 --hidden-dim 128 --x-transf-dim 128 --knowledge-dim 128 --train-num-z-samples 1 --test-num-z-samples 32 --lr 1e-3 --beta 1 --num-epochs 200 --noise 0.2 --min-num-context 0 --max-num-context 10 --text-encoder set --knowledge-merge sum --train-size 5000 --val-size 2000 --knowledge-dropout 0.3 --p-corrupt-val-clean 0.0 --p-corrupt-val-corrupt 1.0 --p-corrupt-train $p_corrupt --seed $seed --use-knowledge
        python models/train.py

        # CREDINP
        echo "[$(date)] Running CREDINP, p_corrupt=$p_corrupt, seed=$seed"
        python config.py --project-name $PROJECT_NAME --dataset corrupted-sinusoids --num-targets 100 --batch-size 64 --hidden-dim 128 --x-transf-dim 128 --knowledge-dim 128 --train-num-z-samples 1 --test-num-z-samples 32 --lr 1e-3 --beta 1 --num-epochs 200 --noise 0.2 --min-num-context 0 --max-num-context 10 --text-encoder set --knowledge-merge sum --train-size 5000 --val-size 2000 --knowledge-dropout 0.3 --p-corrupt-val-clean 0.0 --p-corrupt-val-corrupt 1.0 --p-corrupt-train $p_corrupt --seed $seed --use-knowledge --use-credibility
        python models/train.py

        # CREDINP_REUSE
        echo "[$(date)] Running CREDINP_REUSE, p_corrupt=$p_corrupt, seed=$seed"
        python config.py --project-name $PROJECT_NAME --dataset corrupted-sinusoids --num-targets 100 --batch-size 64 --hidden-dim 128 --x-transf-dim 128 --knowledge-dim 128 --train-num-z-samples 1 --test-num-z-samples 32 --lr 1e-3 --beta 1 --num-epochs 200 --noise 0.2 --min-num-context 0 --max-num-context 10 --text-encoder set --knowledge-merge sum --train-size 5000 --val-size 2000 --knowledge-dropout 0.3 --p-corrupt-val-clean 0.0 --p-corrupt-val-corrupt 1.0 --p-corrupt-train $p_corrupt --seed $seed --use-knowledge --use-credibility --reuse-rho-from-context
        python models/train.py

    done
done

echo "=============================================="
echo "All experiments completed!"
