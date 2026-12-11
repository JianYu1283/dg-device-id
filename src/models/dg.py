"""Domain-generalization components for packet-sequence device ID.

In the single-source DD setting the 'domain' is the DEVICE (pseudo-domain):
learning features invariant to which specific device produced the traffic
(within a category) is expected to transfer to an unseen dataset.
These are reusable pieces; the training loops live in the runner.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd=1.0):
    return GradientReversal.apply(x, lambd)


class DomainDiscriminator(nn.Module):
    """Predicts the device (pseudo-domain) from penultimate feature z."""

    def __init__(self, feat_dim, n_domains, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, n_domains),
        )

    def forward(self, z):
        return self.net(z)


def coral_loss(a, b):
    """CORAL: squared Frobenius norm of covariance difference."""
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    ca = (a.t() @ a) / max(a.size(0) - 1, 1)
    cb = (b.t() @ b) / max(b.size(0) - 1, 1)
    return ((ca - cb) ** 2).sum() / (4.0 * a.size(1) ** 2)


def group_losses(logits, y, group_ids, n_groups):
    """Per-group cross-entropy losses (for GroupDRO)."""
    losses = []
    for g in range(n_groups):
        mask = group_ids == g
        if mask.sum() > 0:
            losses.append(F.cross_entropy(logits[mask], y[mask]))
        else:
            losses.append(torch.zeros((), device=logits.device))
    return torch.stack(losses)
