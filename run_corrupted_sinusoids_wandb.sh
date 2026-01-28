#!/bin/bash
# Run experiments for corrupted sinusoids with different models and corruption levels

# Common hyperparameters (consistent with existing sinusoids experiments)
COMMON_ARGS="--dataset corrupted-sinusoids \
    --num-targets 100 \
    --batch-size 64 \
    --hidden-dim 128 \
    --x-transf-dim 128 \
    --train-num-z-samples 1 \
    --test-num-z-samples 32 \
    --lr 1e-3 \
    --beta 1 \
    --num-epochs 200 \
    --noise 0.2 \
    --min-num-context 0 \
    --max-num-context 10 \
    --text-encoder set \
    --knowledge-merge sum \
    --knowledge-dim 128 \
    --train-size 5000 \
    --val-size 2000 \
    --knowledge-dropout 0.3"

PROJECT_NAME="corrupted-sinusoids-experiments-second-attempt"

# Experiment 1: NP clean-only (p_corrupt_train=0.0)
echo "Running Experiment 1: NP clean-only"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge False \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

# Experiment 2: INP clean-only
echo "Running Experiment 2: INP clean-only"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

# Experiment 3: Cred-INP clean-only
echo "Running Experiment 3: Cred-INP clean-only"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --use-credibility \
    --p-corrupt-train 0.0 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

# Experiment 4: NP mixed (p_corrupt_train=0.3)
echo "Running Experiment 4: NP mixed"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge False \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

# Experiment 5: INP mixed
echo "Running Experiment 5: INP mixed"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

# Experiment 6: Cred-INP mixed
echo "Running Experiment 6: Cred-INP mixed"
python config.py --project-name $PROJECT_NAME \
    $COMMON_ARGS \
    --use-knowledge True \
    --use-credibility \
    --p-corrupt-train 0.3 \
    --p-corrupt-val-clean 0.0 \
    --p-corrupt-val-corrupt 1.0 \
    --seed 0
python models/train.py

echo "All experiments completed!"
