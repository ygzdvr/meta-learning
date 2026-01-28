#!/usr/bin/env python3
"""
Analyze Cred-INP experiment results from saved models and configs.

Usage:
    python analyze_credinp_results.py --project credinp-production-v1
    python analyze_credinp_results.py --project credinp-production-v1 --export results.csv
"""

import argparse
import os
import glob
import toml
import torch
import pandas as pd
import numpy as np
from collections import defaultdict


def load_experiment_results(saves_dir, project_name):
    """Load all experiment results for a project."""
    project_dir = os.path.join(saves_dir, project_name)
    if not os.path.exists(project_dir):
        raise ValueError(f"Project directory not found: {project_dir}")

    results = []
    for run_dir in glob.glob(os.path.join(project_dir, "*")):
        if not os.path.isdir(run_dir):
            continue

        config_path = os.path.join(run_dir, "config.toml")
        model_path = os.path.join(run_dir, "model_best.pt")

        if not os.path.exists(config_path):
            print(f"Warning: No config.toml in {run_dir}")
            continue

        # Load config
        config = toml.load(config_path)

        # Determine model type
        use_knowledge = config.get("use_knowledge", False)
        use_credibility = config.get("use_credibility", False)
        reuse_rho = config.get("reuse_rho_from_context", False)

        if not use_knowledge:
            model_type = "NP"
        elif not use_credibility:
            model_type = "INP"
        elif reuse_rho:
            model_type = "CREDINP_REUSE"
        else:
            model_type = "CREDINP"

        result = {
            "run_dir": os.path.basename(run_dir),
            "model_type": model_type,
            "seed": config.get("seed", 0),
            "p_corrupt_train": config.get("p_corrupt_train", 0.0),
            "has_checkpoint": os.path.exists(model_path),
            "hidden_dim": config.get("hidden_dim", 128),
            "knowledge_dim": config.get("knowledge_dim", 128),
            "knowledge_dropout": config.get("knowledge_dropout", 0.3),
            "beta": config.get("beta", 1.0),
            "lr": config.get("lr", 1e-3),
        }

        results.append(result)

    return pd.DataFrame(results)


def summarize_results(df):
    """Print summary of experiment results."""
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)

    print(f"\nTotal runs: {len(df)}")
    print(f"Runs with checkpoints: {df['has_checkpoint'].sum()}")

    print("\n--- Runs by Model Type ---")
    print(df.groupby("model_type").size().to_string())

    print("\n--- Runs by Corruption Level ---")
    print(df.groupby("p_corrupt_train").size().to_string())

    print("\n--- Experiment Matrix (Model × Corruption) ---")
    matrix = df.pivot_table(
        index="model_type",
        columns="p_corrupt_train",
        values="run_dir",
        aggfunc="count",
        fill_value=0,
    )
    print(matrix.to_string())

    print("\n--- Seeds per Configuration ---")
    seeds_per_config = df.groupby(["model_type", "p_corrupt_train"])["seed"].nunique()
    print(seeds_per_config.to_string())

    # Check for missing experiments
    expected_models = ["NP", "INP", "CREDINP", "CREDINP_REUSE"]
    expected_corruptions = [0.0, 0.3, 0.5]
    expected_seeds = [0, 1, 2]

    print("\n--- Missing Experiments ---")
    missing = []
    for model in expected_models:
        for p_corrupt in expected_corruptions:
            for seed in expected_seeds:
                mask = (
                    (df["model_type"] == model)
                    & (df["p_corrupt_train"] == p_corrupt)
                    & (df["seed"] == seed)
                )
                if not mask.any():
                    missing.append(f"{model}, p_corrupt={p_corrupt}, seed={seed}")

    if missing:
        for m in missing[:10]:  # Show first 10
            print(f"  - {m}")
        if len(missing) > 10:
            print(f"  ... and {len(missing) - 10} more")
    else:
        print("  None - all expected experiments present!")


def main():
    parser = argparse.ArgumentParser(description="Analyze Cred-INP experiment results")
    parser.add_argument(
        "--project", type=str, required=True, help="Project name in saves/"
    )
    parser.add_argument(
        "--saves-dir", type=str, default="./saves", help="Directory containing saves"
    )
    parser.add_argument(
        "--export", type=str, default=None, help="Export results to CSV file"
    )
    args = parser.parse_args()

    print(f"Loading results from: {args.saves_dir}/{args.project}")

    df = load_experiment_results(args.saves_dir, args.project)

    if df.empty:
        print("No experiment results found!")
        return

    summarize_results(df)

    if args.export:
        df.to_csv(args.export, index=False)
        print(f"\nResults exported to: {args.export}")


if __name__ == "__main__":
    main()
