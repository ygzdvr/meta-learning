import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from datasets import load_from_disk

ROOT = "data/"


class CorruptedSinusoids(Dataset):
    """
    Synthetic sinusoids dataset with potentially corrupted knowledge.

    DGP:
    - a ~ Uniform[-1, 1]
    - b_true ~ Uniform[0, 6]
    - c ~ Uniform[-1, 1]
    - x ~ Uniform[x_min, x_max], shape [T, 1]
    - y = a*x + sin(b_true*x) + c + Normal(0, noise_std)

    Knowledge corruption:
    - With prob (1 - p_corrupt): b_obs = b_true
    - With prob p_corrupt: b_obs ~ Uniform[0, 6] (independent)
    """

    def __init__(
        self,
        split,
        num_targets,
        noise_std,
        p_corrupt,
        seed,
        size,
        x_min=-5.0,
        x_max=5.0,
    ):
        self.split = split
        self.num_targets = num_targets
        self.noise_std = noise_std
        self.p_corrupt = p_corrupt
        self.size = size
        self.x_min = x_min
        self.x_max = x_max

        # Set seed for reproducibility (different seeds for different splits)
        split_offset = {"train": 0, "val": 1, "test": 2, "val_clean": 3, "val_corrupt": 4}
        self.rng = np.random.RandomState(seed + split_offset.get(split, 0))

        # Pre-generate all data
        self._generate_data()

        # Dataset attributes
        self.knowledge_input_dim = 1
        self.input_dim = 1
        self.output_dim = 1
        self.dim_x = 1
        self.dim_y = 1

    def _generate_data(self):
        """Pre-generate all curves and their knowledge."""
        self.data = []
        for _ in range(self.size):
            # Sample true parameters
            a = self.rng.uniform(-1, 1)
            b_true = self.rng.uniform(0, 6)
            c = self.rng.uniform(-1, 1)

            # Generate x uniformly
            x = np.linspace(self.x_min, self.x_max, self.num_targets)

            # Generate y with noise
            y = a * x + np.sin(b_true * x) + c
            y = y + self.rng.normal(0, self.noise_std, size=y.shape)

            # Corrupt knowledge with probability p_corrupt
            if self.rng.rand() < self.p_corrupt:
                b_obs = self.rng.uniform(0, 6)  # Independent sample
            else:
                b_obs = b_true

            self.data.append({
                "x": x,
                "y": y,
                "a": a,
                "b_true": b_true,
                "b_obs": b_obs,
                "c": c,
            })

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        item = self.data[idx]
        x = torch.tensor(item["x"], dtype=torch.float32).unsqueeze(-1)  # [T, 1]
        y = torch.tensor(item["y"], dtype=torch.float32).unsqueeze(-1)  # [T, 1]
        # Knowledge is b_obs
        knowledge = torch.tensor([item["b_obs"]], dtype=torch.float32).unsqueeze(0)  # [1, 1]

        return x, y, knowledge, idx


class SetKnowledgeTrendingSinusoids(Dataset):
    def __init__(
        self,
        split="train",
        root=f"{ROOT}/trending-sinusoids",
        knowledge_type="full",
        split_file="splits",
    ):
        self.data = pd.read_csv(f"{root}/data.csv")
        self.knowledge = pd.read_csv(f"{root}/knowledge.csv")
        self.value_cols = [c for c in self.data.columns if c.isnumeric()]
        self.dim_x = 1
        self.dim_y = 1
        if split_file is None:
            split_file = "splits"
        self.train_test_val_split = pd.read_csv(f"{root}/{split_file}.csv")
        self.split = split
        self.knowledge_type = knowledge_type
        self.knowledge_input_dim = 4

        self._split_data()

    def _split_data(self):
        if self.split == "train":
            train_ids = self.train_test_val_split[
                self.train_test_val_split["split"] == "train"
            ].curve_id
            self.data = self.data[self.data.curve_id.isin(train_ids)]
        elif self.split == "val" or self.split == "valid":
            val_ids = self.train_test_val_split[
                self.train_test_val_split["split"] == "val"
            ].curve_id
            self.data = self.data[self.data.curve_id.isin(val_ids)]
        elif self.split == "test":
            test_ids = self.train_test_val_split[
                self.train_test_val_split["split"] == "test"
            ].curve_id
            self.data = self.data[self.data.curve_id.isin(test_ids)]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        y = self.data.iloc[idx, :][self.value_cols].values
        x = np.linspace(-2, 2, len(y))
        curve_id = self.data.iloc[idx]["curve_id"]

        knowledge = self.get_knowledge(curve_id)

        x = torch.tensor(x, dtype=torch.float32).unsqueeze(
            -1
        )  # [bs,  num_points, x_size]
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(
            -1
        )  # [bs,  num_points, x_size]

        return x, y, knowledge

    def get_knowledge(self, curve_id):
        knowledge = (
            self.knowledge[self.knowledge.curve_id == curve_id]
            .drop("curve_id", axis=1)
            .values
        )
        knowledge = torch.tensor(knowledge, dtype=torch.float32).reshape(3, 1)
        indicator = torch.eye(3)
        knowledge = torch.cat([indicator, knowledge], dim=1)

        if self.knowledge_type == "abc":
            revealed = np.random.choice([0, 1, 2])
            mask = torch.zeros((3, 1))
            mask[revealed] = 1.0
            knowledge = knowledge * mask
        elif self.knowledge_type == "abc2":
            mask = torch.zeros((3, 1))
            num_revealed = np.random.choice([1, 2])
            revealed = np.random.choice([0, 1, 2], num_revealed, replace=False)
            mask[revealed] = 1.0
            knowledge = knowledge * mask
        elif self.knowledge_type == "a":
            knowledge = knowledge[0, :].unsqueeze(0)
        elif self.knowledge_type == "b":
            knowledge = knowledge[1, :].unsqueeze(0)
        elif self.knowledge_type == "c":
            knowledge = knowledge[2, :].unsqueeze(0)
        elif self.knowledge_type == "full":
            pass
        elif self.knowledge_type == "none":
            knowledge = torch.zeros_like(knowledge)
        else:
            raise NotImplementedError

        return knowledge


class SetKnowledgeTrendingSinusoidsDistShift(SetKnowledgeTrendingSinusoids):
    def __init__(
        self,
        split="train",
        root="./data/trending-sinusoids-dist-shift",
        knowledge_type="full",
        split_file="splits",
    ):
        super().__init__(
            split=split, root=root, knowledge_type=knowledge_type, split_file=split_file
        )


class Temperatures(Dataset):
    def __init__(
        self, split="train", root="./data/temperatures", knowledge_type="min_max"
    ):
        region = "AK"
        self.data = pd.read_csv(f"{root}/2021-2022_{region}.csv")
        self.splits = pd.read_csv(f"{root}/2021-2022_{region}_splits.csv")
        if knowledge_type == "desc":
            self.knowledge_df = pd.read_csv(
                f"{root}/2021-2022_{region}_gpt_descriptions.csv"
            )
        elif knowledge_type in ["min_max", "min_max_month"]:
            self.knowledge_df = pd.read_csv(f"{root}/2021-2022_{region}_knowledge.csv")
        elif knowledge_type == "llama_embed":
            knowledge_ds = load_from_disk(
                f"{root}/2021-2022_{region}_desc-embeded-llama"
            )
            self.knowledge_df = knowledge_ds.to_pandas()

        self.knowledge_type = knowledge_type
        if knowledge_type == "min_max":
            self.knowledge_input_dim = 2
        elif knowledge_type == "min_max_month":
            self.knowledge_input_dim = 3
        elif knowledge_type == "desc":
            self.knowledge_input_dim = None
        elif knowledge_type == "llama_embed":
            self.knowledge_input_dim = 4096
        else:
            raise NotImplementedError

        self.split = split
        if self.split == "train":
            dates = self.splits[self.splits.split == "train"].LST_DATE
        elif self.split == "val" or self.split == "valid":
            dates = self.splits[self.splits.split == "val"].LST_DATE
        elif self.split == "test":
            dates = self.splits[self.splits.split == "test"].LST_DATE

        self.data = self.data[self.data.LST_DATE.isin(dates)]

        self.dim_x = 1
        self.dim_y = 1

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        y = self.data.iloc[idx, 1:].values
        lst_date = self.data.iloc[idx, 0]
        k_idx = self.knowledge_df[self.knowledge_df.LST_DATE == lst_date].index[0]
        x = np.linspace(-2, 2, len(y))
        if self.knowledge_type == "min_max":
            knowledge = self.knowledge_df[["min", "max"]].iloc[k_idx, :].values
            knowledge = torch.tensor(knowledge, dtype=torch.float32)
        elif self.knowledge_type == "min_max_month":
            knowledge = self.knowledge_df[["min", "max", "month"]].iloc[k_idx, :].values
            knowledge = torch.tensor(knowledge, dtype=torch.float32)
        elif self.knowledge_type == "desc":
            knowledge = self.knowledge_df.iloc[k_idx, :].description
        elif self.knowledge_type == "llama_embed":
            knowledge = self.knowledge_df.iloc[k_idx, :].embed[0]
            knowledge = torch.tensor(knowledge)
        else:
            raise NotImplementedError

        x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

        return x, y, knowledge
