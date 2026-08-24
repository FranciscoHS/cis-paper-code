"""Shared model + data primitives for the F=100, N=50, p=0.02 toy model.

The trained checkpoints in weights/ are state_dicts with keys ``W_in`` and
``W_out`` matching the parameters on :class:`SimpleMLP`, so they load with
``model.load_state_dict(torch.load(path))`` and also with a plain
``torch.load(path)`` if you only want the raw tensors.
"""
import torch
import torch.nn as nn
import numpy as np

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SimpleMLP(nn.Module):
    """Single hidden layer: y = W_out @ relu(W_in @ x), no biases."""

    def __init__(self, n_features, n_neurons):
        super().__init__()
        self.W_in = nn.Parameter(torch.randn(n_neurons, n_features) * 0.01)
        self.W_out = nn.Parameter(torch.randn(n_features, n_neurons) * 0.01)

    def forward(self, x):
        return (self.W_out @ torch.relu(self.W_in @ x.T)).T


def random_embedding(n_features, d_embed, seed, device=DEVICE):
    """Fixed (F, d) embedding with unit-norm rows; unembedding is its transpose.

    This is the Braun et al. embedding: each feature is a random near-orthogonal
    unit direction in a d_embed-dimensional residual stream. With d_embed > F the
    map x -> x @ W_E is injective (W_E has full row rank), so the embedding is a
    lossless change of basis.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    W_E = torch.randn(n_features, d_embed, generator=g)
    W_E = W_E / W_E.norm(dim=1, keepdim=True)
    return W_E.to(device)


def effective_weights(W_in, W_out, W_E):
    """Collapse an embedded model to its equivalent axis-aligned (N,F)/(F,N) form.

    For input feature j active, the neuron preactivation is (W_in @ W_E.T)[:, j],
    so W_in_eff is the feature->neuron encoder ("codeword" matrix) and W_out_eff
    the neuron->feature decoder. The forward pass through (W_in_eff, W_out_eff) is
    identical to the embedded forward.
    """
    W_in_eff = W_in @ W_E.T          # (N, F)
    W_out_eff = W_E @ W_out          # (F, N)
    return W_in_eff, W_out_eff


def generate_batch(batch_size, n_features, p, device=DEVICE):
    """Sparse Bernoulli-Uniform features with target y = relu(x).

    Each entry is active w.p. ``p``; active values are uniform on (-1, 1).
    """
    mask = (torch.rand(batch_size, n_features, device=device) < p).float()
    values = torch.rand(batch_size, n_features, device=device) * 2 - 1
    x = mask * values
    y = torch.relu(x)
    return x, y


def evaluate_per_feature_mse(W_in, W_out, n_features, p, n_batches=100,
                             batch_size=2048, seed=9999, device=DEVICE,
                             condition="xpos"):
    """Per-feature MSE on the sparse Bernoulli-Uniform eval distribution.

    condition="xpos": MSE conditioned on the feature being active with x > 0
    (the original Fig 2 convention).
    condition="all": unconditional MSE over every sample of the training
    distribution -- inactive samples (where the error is pure interference
    leakage) and negative-active samples included.
    """
    torch.manual_seed(seed)
    err_sum = torch.zeros(n_features, device=device)
    cnt = torch.zeros(n_features, device=device)
    with torch.no_grad():
        for _ in range(n_batches):
            x, y = generate_batch(batch_size, n_features, p, device=device)
            yhat = torch.relu(x @ W_in.T) @ W_out.T
            if condition == "xpos":
                w = (x > 0).float()
            elif condition == "all":
                w = torch.ones_like(x)
            else:
                raise ValueError(f"unknown condition {condition!r}")
            err_sum += ((yhat - y) ** 2 * w).sum(dim=0)
            cnt += w.sum(dim=0)
    return (err_sum / cnt.clamp_min(1)).cpu().numpy()
