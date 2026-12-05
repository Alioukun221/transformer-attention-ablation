"""Root Mean Square Layer Normalization (RMSNorm) from scratch.

Reference:
    Zhang & Sennrich (2019), "Root Mean Square Layer Normalization", NeurIPS 2019.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class RMSNorm(nn.Module):
    r"""Root Mean Square Layer Normalization.

    Given an input vector $x \in \mathbb{R}^d$, computes:
    $$\text{RMS}(x) = \sqrt{\frac{1}{d} \sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad
      \text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma$$
    where $\gamma \in \mathbb{R}^d$ is a learnable gain parameter initialized to $\mathbf{1}_d$.
    Accumulation is performed in FP32 to prevent underflow/overflow under mixed precision.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"RMSNorm dimension must be positive, got {dim}.")
        if eps <= 0.0:
            raise ValueError(f"RMSNorm eps must be strictly positive, got {eps}.")
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: Tensor) -> Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        """Apply RMSNorm over the last tensor dimension.

        Args:
            x: Input tensor of shape `(..., dim)`.

        Returns:
            Normalized tensor of shape `(..., dim)` and dtype matching `x.dtype`.
        """
        normed = self._norm(x.float()) * self.weight.float()
        return normed.to(dtype=x.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"
