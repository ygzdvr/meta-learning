import torch
import wandb
import numpy as np
import os
import sys
import toml
import optuna

sys.path.insert(0, os.path.dirname(os.path.abspath(os.path.join(__file__, os.pardir))))
from dataset.utils import setup_dataloaders
from models.inp import INP
from models.loss import ELBOLoss

EVAL_ITER = 500
SAVE_ITER = 500
MAX_EVAL_IT = 50


class Trainer:
    def __init__(self, config, save_dir, load_path=None, last_save_it=0):
        self.config = config
        self.last_save_it = last_save_it
        self.global_step = 0  # Track global step for wandb logging

        self.device = config.device
        self.train_dataloader, self.val_dataloader, _, extras = setup_dataloaders(
            config
        )

        for k, v in extras.items():
            config.__dict__[k] = v

        self.num_epochs = config.num_epochs

        self.model = INP(config)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=config.lr, weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=config.num_epochs * len(self.train_dataloader)
        )

        # Early stopping
        self.patience = 10  # Stop if no improvement for 10 evals
        self.patience_counter = 0

        self.loss_func = ELBOLoss(beta=config.beta)
        if load_path is not None:
            print(f"Loading model from state dict {load_path}")
            state_dict = torch.load(load_path)
            self.model.load_state_dict(state_dict, strict=False)
            loaded_states = set(state_dict.keys())

        own_trainable_states = []
        print("Trainable parameters:")
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                print(name)
                own_trainable_states.append(name)

        if load_path is not None:
            own_trainable_states = set(own_trainable_states)
            print("\n States not loaded from state dict:")
            print(
                *sorted(list(own_trainable_states.difference(loaded_states))), sep="\n"
            )
            print("Unknown states:")
            print(
                *sorted(
                    list(loaded_states.difference(set(self.model.state_dict().keys())))
                ),
                sep="\n",
            )

        self.save_dir = save_dir

    def get_loss(self, x_context, y_context, x_target, y_target, knowledge):
        if self.config.sort_context:
            x_context, indices = torch.sort(x_context, dim=1)
            y_context = torch.gather(y_context, 1, indices)
        if self.config.use_knowledge:
            output = self.model(
                x_context,
                y_context,
                x_target,
                y_target=y_target,
                knowledge=knowledge,
            )
        else:
            output = self.model(
                x_context, y_context, x_target, y_target=y_target, knowledge=None
            )
        loss, kl, negative_ll = self.loss_func(output, y_target)

        results = {"loss": loss, "kl": kl, "negative_ll": negative_ll}

        return results

    def run_batch_train(self, batch):
        context, target, knowledge, ids = batch
        x_context, y_context = context
        x_target, y_target = target
        x_context = x_context.to(self.device)
        y_context = y_context.to(self.device)
        x_target = x_target.to(self.device)
        y_target = y_target.to(self.device)

        results = self.get_loss(x_context, y_context, x_target, y_target, knowledge)

        return results

    def run_batch_eval(self, batch, num_context=5):
        context, target, knowledge, ids = batch
        x_target, y_target = target
        x_target = x_target.to(self.device)
        y_target = y_target.to(self.device)

        context_idx = np.random.choice(x_target.shape[1], num_context, replace=False)

        x_context, y_context = x_target[:, context_idx, :], y_target[:, context_idx, :]

        results = self.get_loss(x_context, y_context, x_target, y_target, knowledge)

        return results

    def train(self):
        it = 0
        min_eval_loss = np.inf
        for epoch in range(self.num_epochs + 1):
            # self.scheduler.step()
            for batch in self.train_dataloader:
                self.model.train()
                self.optimizer.zero_grad()
                results = self.run_batch_train(batch)
                loss = results["loss"]
                kl = results["kl"]
                negative_ll = results["negative_ll"]
                loss.backward()
                self.optimizer.step()
                self.scheduler.step()
                self.global_step += 1
                wandb.log({
                    "train_loss": loss,
                    "train_negative_ll": negative_ll,
                    "train_kl": kl,
                }, step=self.global_step)

                if it % EVAL_ITER == 0 and it > 0:
                    losses, val_loss = self.eval()
                    mean_eval_loss = np.mean(list(losses.values()))
                    eval_log = {"mean_eval_loss": mean_eval_loss, "eval_loss": val_loss}
                    for k, v in losses.items():
                        eval_log[f"eval_loss_{k}"] = v
                    wandb.log(eval_log, step=self.global_step)

                    if val_loss < min_eval_loss and it > 1500:
                        min_eval_loss = val_loss
                        self.patience_counter = 0  # Reset counter on improvement
                        torch.save(
                            self.model.state_dict(), f"{self.save_dir}/model_best.pt"
                        )
                        torch.save(
                            self.optimizer.state_dict(),
                            f"{self.save_dir}/optim_best.pt",
                        )
                        print(f"Best model saved at iteration {self.last_save_it + it}")
                    elif it > 1500:
                        self.patience_counter += 1
                        if self.patience_counter >= self.patience:
                            print(f"Early stopping at iteration {it}")
                            return min_eval_loss

                it += 1

        return min_eval_loss

    def eval(self):
        print("Evaluating")
        self.model.eval()

        # Determine context sizes to evaluate
        loss_num_context = [3, 5, 10]
        if self.config.min_num_context == 0:
            loss_num_context = [0] + loss_num_context
        # Filter context sizes to respect max_num_context
        loss_num_context = [n for n in loss_num_context if n <= self.config.max_num_context]

        # Check if val_dataloader is a dict (multi-split)
        is_multi_split = isinstance(self.val_dataloader, dict)

        if is_multi_split:
            all_results = {}
            clean_nll = None  # For best checkpoint selection

            for split_name, split_loader in self.val_dataloader.items():
                split_results = self._eval_single_split(split_loader, loss_num_context, split_name)
                all_results[split_name] = split_results

                # Use clean validation NLL for checkpoint selection
                if split_name == "clean":
                    clean_nll = split_results.get("mean_nll", split_results.get("val_loss", np.inf))

            # Return clean NLL for checkpoint selection
            # Flatten results for backward compatibility
            flat_losses = {}
            for split_name, split_results in all_results.items():
                for key, value in split_results.get("losses_by_context", {}).items():
                    flat_losses[f"{split_name}_ctx{key}"] = value

            return flat_losses, clean_nll if clean_nll is not None else np.inf
        else:
            # Original single-split evaluation
            split_results = self._eval_single_split(self.val_dataloader, loss_num_context, None)
            return split_results.get("losses_by_context", {}), split_results.get("val_loss", np.inf)

    def _eval_single_split(self, dataloader, loss_num_context, split_name=None):
        """Evaluate on a single data split."""
        losses_dict = {n: [] for n in loss_num_context}
        nll_dict = {n: [] for n in loss_num_context}
        kl_dict = {n: [] for n in loss_num_context}
        val_losses = []
        rho_ctx_values = []
        rho_tgt_values = []

        with torch.no_grad():
            it = 0
            for batch in dataloader:
                for num_context in loss_num_context:
                    results = self.run_batch_eval(batch, num_context=num_context)
                    loss = results["loss"]
                    nll = results["negative_ll"]
                    kl = results["kl"]
                    losses_dict[num_context].append(loss.to("cpu").item())
                    nll_dict[num_context].append(nll.to("cpu").item())
                    kl_dict[num_context].append(kl.to("cpu").item())

                    # Collect rho_ctx values (inference-time credibility)
                    if self.model.last_rho_ctx is not None:
                        rho_ctx_values.append(self.model.last_rho_ctx.detach().cpu())

                # Run training-style forward to get rho_tgt
                # Temporarily switch to train mode for posterior path, then restore
                was_training = self.model.training
                self.model.train()
                val_results = self.run_batch_train(batch)
                val_losses.append(val_results["loss"].to("cpu").item())

                # Collect rho_tgt values (posterior-side credibility during training)
                if self.model.last_rho_tgt is not None:
                    rho_tgt_values.append(self.model.last_rho_tgt.detach().cpu())

                # Restore original mode
                self.model.train(was_training)

                it += 1
                if it > MAX_EVAL_IT:
                    break

        # Aggregate results
        losses_by_context = {k: np.mean(v) for k, v in losses_dict.items()}
        nll_by_context = {k: np.mean(v) for k, v in nll_dict.items()}
        kl_by_context = {k: np.mean(v) for k, v in kl_dict.items()}
        val_loss = np.mean(val_losses)
        mean_nll = np.mean([np.mean(v) for v in nll_dict.values()])

        # Build log dict and log once (less overhead)
        prefix = f"val/{split_name}/" if split_name else "val/"
        log_dict = {}

        for n in loss_num_context:
            log_dict[f"{prefix}nll_ctx{n}"] = nll_by_context[n]
            log_dict[f"{prefix}loss_ctx{n}"] = losses_by_context[n]
            log_dict[f"{prefix}kl_ctx{n}"] = kl_by_context[n]

        # Log credibility metrics separately for context (prior) and target (posterior)
        if rho_ctx_values:
            all_rho_ctx = torch.cat(rho_ctx_values, dim=0).detach().cpu().flatten().numpy()
            log_dict[f"{prefix}rho_ctx_mean"] = float(np.mean(all_rho_ctx))
            log_dict[f"{prefix}rho_ctx_std"] = float(np.std(all_rho_ctx))

        if rho_tgt_values:
            all_rho_tgt = torch.cat(rho_tgt_values, dim=0).detach().cpu().flatten().numpy()
            log_dict[f"{prefix}rho_tgt_mean"] = float(np.mean(all_rho_tgt))
            log_dict[f"{prefix}rho_tgt_std"] = float(np.std(all_rho_tgt))

        wandb.log(log_dict, step=self.global_step)

        # Log histograms separately (wandb.Histogram objects)
        if rho_ctx_values:
            wandb.log({f"{prefix}rho_ctx_hist": wandb.Histogram(all_rho_ctx)}, step=self.global_step)
        if rho_tgt_values:
            wandb.log({f"{prefix}rho_tgt_hist": wandb.Histogram(all_rho_tgt)}, step=self.global_step)

        return {
            "losses_by_context": losses_by_context,
            "nll_by_context": nll_by_context,
            "kl_by_context": kl_by_context,
            "val_loss": val_loss,
            "mean_nll": mean_nll,
        }


def get_device():
    use_gpu = torch.cuda.is_available()
    if use_gpu:
        device = torch.device("cuda:{}".format(0))
    else:
        device = "cpu"
    print("Using device: {}".format(device))
    return device


def get_model_type(config):
    """Determine model type based on config for run naming."""
    if not getattr(config, "use_knowledge", False):
        return "NP"
    elif getattr(config, "use_credibility", False):
        return "CREDINP"
    else:
        return "INP"


def get_run_name(config):
    """Generate a deterministic run name based on config."""
    model_type = get_model_type(config)
    p_corrupt = getattr(config, "p_corrupt_train", 0.0)
    seed = config.seed

    if config.dataset == "corrupted-sinusoids":
        return f"{config.dataset}_{model_type}_pcTrain{p_corrupt}_seed{seed}"
    else:
        return f"{config.dataset}_{model_type}_seed{seed}"


def meta_train(trial, config, run_name_prefix="run"):
    device = get_device()
    config.device = device

    # Create save folder and save config
    save_dir = f"./saves/{config.project_name}"
    os.makedirs(save_dir, exist_ok=True)

    # Generate deterministic run name if prefix is "auto" or for corrupted-sinusoids
    if run_name_prefix == "auto" or config.dataset == "corrupted-sinusoids":
        run_name = get_run_name(config)
    else:
        run_name = run_name_prefix

    # Find next available save number
    save_no = [
        int(x.split("_")[-1])
        for x in os.listdir(save_dir)
        if x.startswith(run_name) and x.split("_")[-1].isdigit()
    ]
    if len(save_no) > 0:
        save_no = max(save_no) + 1
    else:
        save_no = 0
    save_dir = f"{save_dir}/{run_name}_{save_no}"
    os.makedirs(save_dir, exist_ok=True)

    trainer = Trainer(config=config, save_dir=save_dir)

    config = trainer.config

    # save config
    config.write_config(f"{save_dir}/config.toml")

    wandb.init(
        project=config.project_name,
        name=f"{run_name}_{save_no}",
        config=vars(config),
    )
    best_eval_loss = trainer.train()
    wandb.finish()

    return best_eval_loss


if __name__ == "__main__":
    # resume_training('run_7')
    import random
    import numpy as np
    from config import Config

    # read config from config.toml
    config = toml.load("config.toml")
    config = Config(**config)

    # set seed
    seed = config.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # begin study
    study = optuna.create_study(direction="minimize")

    study.optimize(
        lambda x: meta_train(x, config=config, run_name_prefix=config.run_name_prefix),
        n_trials=config.n_trials,
    )
