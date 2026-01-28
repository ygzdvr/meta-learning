# Technical Report: Credibility-Gated Informed Neural Processes

## 1. Background and Motivation

### 1.1 Neural Processes (NPs)

Neural Processes are a family of models that learn to predict functions from data. Given a set of **context points** $(x_c, y_c)$ and **target points** $x_t$, an NP predicts the distribution $p(y_t | x_t, x_c, y_c)$.

The key idea is to encode the context into a latent representation $z$:

$$p(y_t | x_t, C) = \int p(y_t | x_t, z) \, p(z | C) \, dz$$

where $C = \{(x_c^i, y_c^i)\}_{i=1}^n$ is the context set.

### 1.2 Informed Neural Processes (INPs)

INPs extend NPs by incorporating **external knowledge** $k$ (e.g., text descriptions, known parameters):

$$p(y_t | x_t, C, k) = \int p(y_t | x_t, z) \, p(z | C, k) \, dz$$

The knowledge $k$ is encoded and merged with the context representation to inform the latent distribution.

**Problem:** When knowledge is incorrect or misleading, the model blindly trusts it, leading to poor predictions.

### 1.3 Credibility Gating (Cred-INP)

The goal is to learn a **credibility gate** $\rho \in [0, 1]$ that controls how much to trust the knowledge:

$$z \sim q(z | R, \rho \cdot k)$$

where:
- $\rho = 1$: fully trust knowledge
- $\rho = 0$: ignore knowledge (fall back to NP behavior)
- $\rho \in (0, 1)$: partial trust

---

## 2. WandB Metrics: What They Mean and How They're Calculated

### 2.1 Training Metrics (Logged Every Iteration)

| Metric | Formula | Description |
|--------|---------|-------------|
| `train_loss` | $\mathcal{L}_{ELBO}$ | Full ELBO loss on training batch |
| `train_negative_ll` | $-\mathbb{E}_{q(z)}[\log p(y_t \| x_t, z)]$ | Reconstruction loss (how well we predict targets) |
| `train_kl` | $KL[q(z\|C,T) \| q(z\|C)]$ | KL divergence between posterior and prior |

**Relationship:** `train_loss = train_negative_ll + β × train_kl`

### 2.2 Evaluation Metrics (Logged Every 500 Iterations)

#### High-Level Metrics

| Metric | What It Is | Used For |
|--------|------------|----------|
| `eval_loss` | **Clean validation NLL only** | Checkpoint selection, early stopping |
| `mean_eval_loss` | Average over ALL splits (clean + corrupt) and ALL context sizes | General monitoring |

**Important:** These are different! For INP:
- `eval_loss` decreases (clean improves)
- `mean_eval_loss` may increase (corrupt degrades, dominates the average)

#### Per-Split, Per-Context Metrics

For each validation split (`clean`, `corrupt`) and context size (`0, 3, 5, 10`):

| Metric | Formula | Description |
|--------|---------|-------------|
| `val/{split}/nll_ctx{N}` | $-\log \frac{1}{S}\sum_{s=1}^{S} p(y_t \| x_t, z^{(s)})$ | Importance-sampled NLL with N context points |
| `val/{split}/loss_ctx{N}` | ELBO loss | Full loss with N context points |
| `val/{split}/kl_ctx{N}` | KL divergence | Prior-posterior divergence with N context points |
| `eval_loss_{split}_ctx{N}` | Same as loss_ctx{N} | Flattened format for backward compatibility |

**Context sizes tested:** 0, 3, 5, 10 (filtered by `max_num_context`)

### 2.3 Credibility Metrics (Cred-INP Only)

| Metric | Formula | Description |
|--------|---------|-------------|
| `val/{split}/rho_mean` | $\mathbb{E}[\rho]$ | Average credibility gate value |
| `val/{split}/rho_std` | $\text{std}(\rho)$ | Standard deviation of credibility |
| `val/{split}/rho_hist` | Histogram | Distribution of ρ values |

**Expected values:**
- Clean validation: `rho_mean ≈ 0.6 - 0.9` (trust correct knowledge)
- Corrupt validation: `rho_mean ≈ 0.3 - 0.5` (be skeptical of wrong knowledge)

### 2.4 How Evaluation Works

```python
def eval(self):
    # For each validation split (clean, corrupt):
    for split_name, split_loader in self.val_dataloader.items():

        # For each context size (0, 3, 5, 10):
        for num_context in [0, 3, 5, 10]:

            # Sample num_context points from targets as context
            context_idx = np.random.choice(x_target.shape[1], num_context)
            x_context = x_target[:, context_idx, :]
            y_context = y_target[:, context_idx, :]

            # Compute loss with this context
            loss, kl, nll = get_loss(x_context, y_context, x_target, y_target, knowledge)

            # Log: val/{split}/nll_ctx{num_context}, etc.

    # Return clean NLL for checkpoint selection
    return losses_dict, clean_nll
```

### 2.5 Expected Behavior by Model Type

#### NP (No Knowledge)

| Metric | Behavior | Why |
|--------|----------|-----|
| `train_loss` | Decreases, stabilizes | Learning from data only |
| `eval_loss` (clean) | Decreases, stabilizes | Same as corrupt (no knowledge used) |
| `eval_loss_corrupt_*` | Same as clean | Knowledge ignored |
| `mean_eval_loss` | Decreases, stabilizes | Both splits behave identically |

#### INP (Always Trust Knowledge)

| Metric | Behavior | Why |
|--------|----------|-----|
| `train_loss` | Decreases | Learning to use knowledge |
| `eval_loss` (clean) | **Decreases significantly** | Correct knowledge helps predictions |
| `eval_loss_corrupt_*` | **Increases** | Wrong knowledge hurts predictions |
| `mean_eval_loss` | May increase | Corrupt loss dominates |

#### Cred-INP (Learned Credibility)

| Metric | Behavior | Why |
|--------|----------|-----|
| `train_loss` | Decreases | Learning when to trust knowledge |
| `eval_loss` (clean) | Decreases (maybe slightly less than INP) | Trusts correct knowledge (ρ high) |
| `eval_loss_corrupt_*` | **Stable/moderate** | Ignores wrong knowledge (ρ low) |
| `mean_eval_loss` | Decreases, stabilizes | Both splits reasonable |
| `rho_mean` (clean) | ~0.6-0.9 | Learns to trust |
| `rho_mean` (corrupt) | ~0.3-0.5 | Learns to be skeptical |

### 2.6 Interpreting Training Curves

**Healthy training:**
```
train_loss:     ████▇▆▅▄▃▂▂▁▁▁▁▁▁▁▁  (decreasing, stabilizing)
eval_loss:      ████▇▆▅▄▃▂▂▁▁▁▁▁▁▁▁  (following train_loss)
```

**Overfitting (what we fixed):**
```
train_loss:     ████▇▆▅▄▃▂▁▁▁▁▁▁▁▁▁  (keeps decreasing)
eval_loss:      ████▇▆▅▄▃▂▂▃▄▅▆▇███  (increases after initial decrease)
```

**INP on corrupt (expected, not a bug):**
```
eval_loss (clean):   ████▇▅▃▂▁▁▁▁▁  (great!)
eval_loss (corrupt): ▁▂▃▄▅▆▇███████  (expected - trusts wrong knowledge)
```

---

## 3. The Problem We Were Facing

### 2.1 Overfitting

The original training showed **validation loss increasing** after initial decrease:

```
eval_loss: ▂▂▁▁▁▁▁▁▁▁▂▃▄▄▅▆▆▅▆▆▆▆▇▇▅▆▇▇▇█▇█
```

**Causes:**
- No learning rate decay → optimizer keeps overshooting
- No regularization → model memorizes training data
- Too many epochs for dataset size

### 2.2 Credibility Gate Not Learning

The Cred-INP behaved identically to regular INP:
- Clean validation: good (trusts correct knowledge)
- Corrupt validation: terrible (trusts incorrect knowledge)

The credibility gate $\rho$ was always ~1, never learning to be skeptical.

**Root cause:** The original credibility computation:

```python
rho = sigmoid(MLP([R, k]))
```

When context size $n = 0$, the context representation $R = \mathbf{0}$ (zero vector). The MLP only sees $[\mathbf{0}, k]$, so it can only learn a function of $k$ itself. It **cannot compare knowledge against observed data**.

---

## 3. Our Solution

### 3.1 Training Improvements

#### Learning Rate Scheduling

We use **cosine annealing** to smoothly decay the learning rate:

$$\eta_t = \eta_{min} + \frac{1}{2}(\eta_{max} - \eta_{min})\left(1 + \cos\left(\frac{t \cdot \pi}{T}\right)\right)$$

This allows the optimizer to:
1. Explore broadly early in training (high LR)
2. Fine-tune and converge later (low LR)

#### Weight Decay (L2 Regularization)

Added $\lambda \|\theta\|^2$ penalty to the loss:

$$\mathcal{L}_{total} = \mathcal{L}_{ELBO} + \lambda \|\theta\|^2$$

with $\lambda = 10^{-5}$. This prevents weights from growing too large and reduces overfitting.

#### Early Stopping

Monitor validation loss and stop if no improvement for 10 evaluation cycles. This prevents the model from overfitting in later training stages.

---

### 3.2 Credibility Gating Redesign

#### Core Insight

To assess whether knowledge is reliable, we need to **compare what the model predicts with vs. without knowledge**. If they agree, the knowledge is consistent with the data. If they disagree significantly, we should be skeptical.

#### Mathematical Formulation

Let $\mu_{no\_k}$ be the predicted latent mean **without** knowledge:
$$\mu_{no\_k} = f_{encoder}(R)$$

Let $\mu_{with\_k}$ be the predicted latent mean **with** knowledge:
$$\mu_{with\_k} = f_{encoder}(R + k)$$

**Disagreement** measures how much knowledge changes the prediction:
$$D = \frac{1}{d} \sum_{i=1}^{d} (\mu_{no\_k}^{(i)} - \mu_{with\_k}^{(i)})^2$$

**Prediction-based credibility** (high disagreement → low credibility):
$$\rho_{pred} = \sigma(-\alpha \cdot D + \beta)$$

where $\alpha$ (scale) and $\beta$ (bias) are learnable parameters.

#### Context-Aware Weighting

The reliability of this disagreement signal depends on **how much context we have**:

- **More context** ($n$ large): $R$ is informative, disagreement is meaningful
- **Less context** ($n$ small): $R$ is near-zero, disagreement is unreliable

We define a **context weight**:
$$w_{ctx} = \sigma\left(\frac{n - 5}{3}\right)$$

This is ~0.27 at $n=0$, ~0.5 at $n=5$, and ~0.73 at $n=10$.

#### Network-Based Credibility

We also keep a learned MLP that can capture patterns the disagreement metric might miss:
$$\rho_{net} = \sigma(MLP([R, k]))$$

#### Combined Credibility

Blend prediction-based and network-based:
$$\rho_{combined} = w_{ctx} \cdot \rho_{pred} + (1 - w_{ctx}) \cdot \rho_{net}$$

With very little context, we should be uncertain (default to 0.5):
$$w_{unc} = \sigma\left(\frac{n - 2}{2}\right)$$

$$\rho_{final} = w_{unc} \cdot \rho_{combined} + (1 - w_{unc}) \cdot 0.5$$

#### Intuition

| Scenario | What happens |
|----------|--------------|
| Lots of context, knowledge agrees with data | $D$ small → $\rho_{pred}$ high → trust knowledge |
| Lots of context, knowledge disagrees | $D$ large → $\rho_{pred}$ low → ignore knowledge |
| Little context | Pull toward 0.5 (uncertain) |
| No context | $\rho \approx 0.5$, partially use knowledge |

---

## 4. The ELBO Loss

The model is trained with the **Evidence Lower Bound (ELBO)**:

$$\mathcal{L}_{ELBO} = -\mathbb{E}_{q(z|C,T)}[\log p(y_t | x_t, z)] + \beta \cdot KL[q(z|C,T) \| q(z|C)]$$

Where:
- First term: reconstruction loss (how well we predict targets)
- Second term: KL divergence between posterior (using targets) and prior (using only context)
- $\beta$: weight on KL term (set to 1)

During **evaluation**, we use importance-sampled NLL:
$$NLL \approx -\log \frac{1}{S} \sum_{s=1}^{S} p(y_t | x_t, z^{(s)})$$

where $z^{(s)} \sim q(z|C)$.

---

## 5. Experimental Setup

### Dataset: Corrupted Sinusoids

Data generating process:
$$y = a \cdot x + \sin(b \cdot x) + c + \epsilon, \quad \epsilon \sim \mathcal{N}(0, 0.2)$$

where $a, c \sim U(-1, 1)$ and $b \sim U(0, 6)$.

**Knowledge:** The frequency parameter $b$.

**Corruption:** With probability $p_{corrupt}$, the provided $b$ is replaced with a random value from $U(0, 6)$.

### Validation Splits

- **Clean split:** $p_{corrupt} = 0$ (knowledge always correct)
- **Corrupt split:** $p_{corrupt} = 1$ (knowledge always wrong)

### Models Compared

1. **NP:** No knowledge used
2. **INP:** Knowledge always trusted ($\rho = 1$)
3. **Cred-INP:** Learned credibility gate

---

## 6. Expected Outcomes

### Training Curves

With our fixes, we expect:
- **Train loss:** Smoothly decreasing (LR scheduler working)
- **Val loss:** Decreasing then stabilizing (not increasing!)
- **Early stopping:** Should trigger, preventing overfitting

### Model Comparison

| Model | Clean Val Loss | Corrupt Val Loss | Behavior |
|-------|----------------|------------------|----------|
| NP | Moderate | Moderate | Ignores knowledge (baseline) |
| INP | **Very low** | **Very high** | Blindly trusts knowledge |
| Cred-INP | Low | **Moderate** | Adapts based on credibility |

### Credibility Values

For Cred-INP, we expect:
- **Clean validation:** $\rho \approx 0.6 - 0.9$ (trust correct knowledge)
- **Corrupt validation:** $\rho \approx 0.3 - 0.5$ (be skeptical of wrong knowledge)

---

## 7. Summary

| Problem | Solution | Mathematical Basis |
|---------|----------|-------------------|
| Overfitting | LR scheduling + weight decay + early stopping | Regularization theory |
| Credibility not learning | Prediction-based disagreement | Compare $\mu_{no\_k}$ vs $\mu_{with\_k}$ |
| Can't assess with little context | Context-scaled weighting | Sigmoid weighting by $n$ |
| Need uncertainty | Pull toward 0.5 when unsure | Bayesian uncertainty principle |

The key insight is that **credibility should be based on whether knowledge agrees with what the data tells us**, not just on the knowledge itself. By comparing predictions with and without knowledge, we can detect when knowledge is misleading and appropriately downweight it.
