"""Swish-Gated Linear Unit (SwiGLU) Feed-Forward Network from scratch.

Reference:
    Shazeer (2020), "GLU Variants Improve Transformer", arXiv:2002.05202.
"""

from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor, nn


class SwiGLU(nn.Module):
    r"""SwiGLU Feed-Forward Network.

    For an input representation $x \in \mathbb{R}^{B \times L \times d_{\text{model}}}$:
    $$\text{SwiGLU}(x) = \big(\text{SiLU}(x W_g) \odot (x W_u)\big) W_d$$
    where $\text{SiLU}(z) = z \cdot \sigma(z)$ and:
    - $W_g \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}$ (gate projection)
    - $W_u \in \mathbb{R}^{d_{\text{model}} \times d_{ff}}$ (up projection)
    - $W_d \in \mathbb{R}^{d_{ff} \times d_{\text{model}}}$ (down projection)
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(
                f"d_model and d_ff must be > 0, got d_model={d_model}, d_ff={d_ff}."
            )
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout}.")

        self.d_model = d_model
        self.d_ff = d_ff
        self.w_gate = nn.Linear(d_model, d_ff, bias=bias)
        self.w_up = nn.Linear(d_model, d_ff, bias=bias)
        self.w_down = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Compute SwiGLU transformation.

        Args:
            x: Input tensor of shape `(B, L, d_model)`.

        Returns:
            Output tensor of shape `(B, L, d_model)`.
        """
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))
