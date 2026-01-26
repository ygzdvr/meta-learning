# Informed Meta-Learning with INPs

This repository contains the code to reproduce the results of the exepriments presented in the paper:

[Towards Automated Knowledge Integration From Human-Interpretable Representations](https://openreview.net/forum?id=NTHMw8S1Ow) published at ICLR 2025

<img src="https://github.com/kasia-kobalczyk/informed-meta-learning/blob/main/figure1.png?raw=true" width="800"/>

For citations, use the following:
```
@inproceedings{
kobalczyk2025towards,
title={Towards Automated Knowledge Integration From Human-Interpretable Representations},
author={Katarzyna Kobalczyk and Mihaela van der Schaar},
booktitle={The Thirteenth International Conference on Learning Representations},
year={2025},
url={https://openreview.net/forum?id=NTHMw8S1Ow}
}
```

## Setup

The `environment.yaml` lists the required packages to reproduce the experiments presented in the paper. To install the evnironment run:

`conda env create -f environment.yaml`

`conda activate inps`

### Dependencies

The `transformers` library is optional and only required if using the RoBERTa text encoder (`--text-encoder roberta`). All other functionality works without it.

## Experiments with Synthetic Data
`jobs/run_sinusoids.sh` contais commands that need to be run to reproduce the experiments with synthetic data

After training the models, results can be analyzed with the following two notebooks:
- `evaluation/evaluate_sinusoids.ipynb` contains the analysis of the base experiments
- `evaluation/evaluate_sinusoids_dist_shift.ipynb` contains the analysis of the train/test distribution shift experiment

## Experiments with the Tempereatures Dataset
`jobs/run_temperatures.sh` contais commands that need to be run to reproduce the experiments with the tempereatures datasets

After training the models, results can be analyzes with `evaluation/evaluate_temperature.ipynb`

## Experiments with Corrupted Sinusoids (Credibility Gating)

The corrupted sinusoids dataset evaluates the credibility gating mechanism (Cred-INP). The dataset generates synthetic sinusoid curves where knowledge (the frequency parameter `b`) may be corrupted with a specified probability.

### Running the Experiments

```bash
bash run_corrupted_sinusoids_wandb.sh
```

This runs 6 experiments:
1. **NP clean-only**: Neural Process without knowledge, trained on clean data
2. **INP clean-only**: Informed NP with knowledge, trained on clean data
3. **Cred-INP clean-only**: INP with credibility gating, trained on clean data
4. **NP mixed**: NP trained with 30% corrupted knowledge
5. **INP mixed**: INP trained with 30% corrupted knowledge
6. **Cred-INP mixed**: Cred-INP trained with 30% corrupted knowledge

### Validation Splits

The corrupted sinusoids dataset uses two validation splits:
- **clean**: All knowledge is correct (p_corrupt=0.0)
- **corrupt**: All knowledge is corrupted (p_corrupt=1.0)

This allows evaluating how well each model performs when knowledge is reliable vs. unreliable.

### Logged Metrics

For each validation split and context size n in [0, 3, 5, 10]:
- `val/{split}/nll_ctx{n}`: Negative log-likelihood
- `val/{split}/loss_ctx{n}`: ELBO loss
- `val/{split}/kl_ctx{n}`: KL divergence

When credibility gating is enabled:
- `val/{split}/rho_mean`: Mean credibility gate value
- `val/{split}/rho_std`: Standard deviation of credibility gate
- `val/{split}/rho_hist`: Histogram of credibility gate values

### Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--use-credibility` | Enable credibility gating mechanism |
| `--p-corrupt-train` | Probability of knowledge corruption during training |
| `--p-corrupt-val-clean` | Corruption probability for clean validation split |
| `--p-corrupt-val-corrupt` | Corruption probability for corrupt validation split |
| `--train-size` | Number of training curves |
| `--val-size` | Number of validation curves per split |
