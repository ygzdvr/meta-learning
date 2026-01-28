# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository implements **Informed Neural Processes (INPs)** for meta-learning with knowledge integration, from the ICLR 2025 paper "Towards Automated Knowledge Integration From Human-Interpretable Representations". INPs extend Neural Processes to incorporate external knowledge (text descriptions, numeric parameters) during meta-learning.

## Commands

### Environment Setup
```bash
conda env create -f environment.yaml
conda activate inps
```

### Training Pipeline
Training requires two steps: (1) generate config, (2) run training.

```bash
# Step 1: Generate config.toml with desired parameters
python config.py --project-name <name> --dataset <dataset> [options]

# Step 2: Run training (reads config.toml)
python models/train.py
```

Example for sinusoids:
```bash
python config.py --project-name INPs_sinusoids --dataset set-trending-sinusoids --use-knowledge True --knowledge-type abc2 --text-encoder set --seed 0
python models/train.py
```

### Running Experiments
Full experiment scripts:
- `jobs/run_sinusoids.sh` - synthetic sinusoid experiments
- `jobs/run_temperatures.sh` - temperature forecasting experiments
- `run_corrupted_sinusoids_wandb.sh` - credibility gating experiments (Cred-INP)

### Pre-commit (Linting)
```bash
pre-commit run --all-files  # Uses ruff for linting and formatting
```

### Evaluation
After training, analyze results using notebooks in `evaluation/`:
- `evaluate_sinusoids.ipynb` - base sinusoid experiments
- `evaluate_sinusoids_dist_shift.ipynb` - distribution shift experiments
- `evaluate_temperature.ipynb` - temperature forecasting

## Architecture

### Model Flow
```
Input: (x_context, y_context, x_target, knowledge)
  │
  ├─► XEncoder (modules.py:34): MLP transforms x → x_transf_dim
  │
  ├─► XYEncoder (modules.py:48): encodes (x,y) pairs into representation R
  │      └── Aggregation: mean, sum, or cross-attention (config.data_agg_func)
  │
  ├─► LatentEncoder (modules.py:224): combines R with knowledge → q(z)
  │      ├── KnowledgeEncoder (modules.py:191): RoBERTa for text, SetEmbedding for numeric
  │      ├── Merge strategies: sum, concat, or mlp (config.knowledge_merge)
  │      └── Optional: credibility gating (rho) via _compute_credibility() when use_credibility=True
  │
  └─► Decoder (modules.py:410): predicts p(y|x,z) for target points
```

### Key Components

**INP Model** (`models/inp.py`): Main model class orchestrating the forward pass. Key methods:
- `forward()`: full forward pass during training
- `encode_globally()`: aggregates context into representation R
- `sample_latent()`: samples z from posterior (uses target during training for ELBO)
- `infer_latent_dist()`: produces latent distribution q(z) via LatentEncoder

**Trainer** (`models/train.py`): Training loop with WandB logging
- Evaluation every 500 iterations (`EVAL_ITER`), max 50 batches per eval (`MAX_EVAL_IT`)
- Early stopping with patience of 10 evaluations (only after iteration 1500)
- Models saved to `./saves/{project_name}/{run_name}_{run_no}/`
- Uses Optuna for hyperparameter search when `n_trials > 1`

**Loss Functions** (`models/loss.py`):
- `ELBOLoss`: variational ELBO = E[log p(y|z)] - β * KL[q(z|C,T) || q(z|C)]
- `NLL`: importance-sampled negative log-likelihood for evaluation
- During training, samples z from q(z|C,T) (posterior using targets); at test time, samples from q(z|C) (prior using only context)

### Datasets (`dataset/dataset.py`)

All datasets return `(x, y, knowledge, id)` tuples via dataloader collate:
- `SetKnowledgeTrendingSinusoids`: y = ax + sin(bx) + c with knowledge (a,b,c)
- `SetKnowledgeTrendingSinusoidsDistShift`: distribution shift variant (train: b~N(2,1), test: b~N(3,1))
- `Temperatures`: real Alaska temperature curves with text descriptions or min/max
- `CorruptedSinusoids`: sinusoids where knowledge (b parameter) may be corrupted with probability p_corrupt

Knowledge types:
- Sinusoids: `abc` (reveal 1 random), `abc2` (reveal 1-2 random), `a`, `b`, `c`, `full`, `none`
- Temperatures: `min_max`, `min_max_month`, `desc`, `llama_embed`

### Configuration (`config.py`)

The `Config` class wraps TOML config as object attributes. Running `python config.py [args]` generates `config.toml` which is read by `train.py`.

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--use-knowledge` | Enable knowledge integration (True/False) |
| `--text-encoder` | Knowledge encoder: `roberta`, `set`, `simple`, `none` |
| `--knowledge-merge` | How to combine knowledge with data: `sum`, `concat`, `mlp` |
| `--knowledge-type` | What knowledge to use (dataset-specific) |
| `--freeze-llm` | Freeze RoBERTa weights (default: True) |
| `--tune-llm-layer-norms` | Only fine-tune LayerNorm in RoBERTa |
| `--beta` | KL divergence weight in ELBO loss |
| `--data-agg-func` | Context aggregation: `mean`, `sum`, `cross-attention` |
| `--use-credibility` | Enable credibility gating (Cred-INP) |
| `--reuse-rho-from-context` | Reuse ρ from context for posterior (avoids target evidence leakage) |
| `--p-corrupt-train` | Knowledge corruption probability during training |
| `--knowledge-dropout` | Probability of dropping knowledge during training |

## Credibility Gating (Cred-INP)

When `--use-credibility` is enabled, the model computes a credibility gate ρ ∈ [0,1] that modulates knowledge: k̃ = ρk.

### Gate Computation (`modules.py:_compute_credibility`)

1. **Prediction-based signal**: Compare latent means with/without knowledge
   - D = mean((μ_no_k - μ_with_k)²)
   - ρ_pred = σ(-s·D + b) where s, b are learnable

2. **Network-based signal**: ρ_net = σ(MLP([R, k]))

3. **Context-size blending**: w_ctx = σ((n-5)/3)
   - ρ_combined = w_ctx·ρ_pred + (1-w_ctx)·ρ_net
   - Note: w_ctx is a **scalar function of n** (same for all batch items)

4. **Uncertainty pullback**: w_unc = σ((n-2)/2)
   - ρ_final = w_unc·ρ_combined + (1-w_unc)·0.5
   - Note: w_unc is also a **scalar function of n**

### Important: n=0 is Unidentifiable

When n=0 (no context), **no per-example detector can distinguish corrupted from clean knowledge** under the corruption model where both share the same marginal distribution. The pull toward 0.5 is a deliberate default for this unidentifiable regime, not a bug fix.

### Logging

The model tracks ρ separately for context (prior) and target (posterior) calls:
- `val/{split}/rho_ctx_mean`: Inference-time credibility (what matters at test)
- `val/{split}/rho_tgt_mean`: Posterior-side credibility during training

**Why rho_tgt may differ from rho_ctx**: During training, the prior call uses n=|C| (context size) while the posterior call uses n=|T| (target size). Since w_ctx and w_unc depend on n, the posterior-side gate systematically sees larger n values, which can make ρ_tgt appear higher. This is expected behavior.

If `--reuse-rho-from-context` is enabled, ρ computed from context is reused for the posterior, preventing the posterior from "learning to be smart" using target evidence unavailable at inference.

## Data Format

Data files in `data/` directory:
- `data.csv`: main data with curve_id and value columns
- `knowledge.csv`: knowledge associated with each curve_id
- `splits.csv`: train/val/test split assignments

## Dependencies

The `transformers` library is optional, only required for RoBERTa text encoder (`--text-encoder roberta`).
