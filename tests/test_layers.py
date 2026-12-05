"""Unit and algebraic invariant tests for RMSNorm, SwiGLU, and RoPE."""

from __future__ import annotations

import pytest
import torch

from transformer_from_scratch.layers import RMSNorm, RotaryEmbedding, SwiGLU


def test_rmsnorm_unit_rms_and_positive_scale_invariance() -> None:
    torch.manual_seed(0)
    norm = RMSNorm(dim=64, eps=1e-8)
    x = torch.randn(4, 16, 64)

    y = norm(x)
    assert y.shape == x.shape

    # With weight = 1, root-mean-square across last dim must equal 1
    rms_out = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms_out, torch.ones_like(rms_out), atol=1e-5)

    # Positive homogeneous scale invariance: RMSNorm(alpha * x) == RMSNorm(x) for alpha > 0
    y_scaled = norm(7.5 * x)
    assert torch.allclose(y, y_scaled, atol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_rmsnorm_mixed_precision_stability_and_gradients(dtype: torch.dtype) -> None:
    torch.manual_seed(1)
    norm = RMSNorm(dim=32, eps=1e-6)
    # Large magnitude activations that could overflow naive FP16 square without FP32 upcast
    x = (torch.randn(2, 8, 32) * 300.0).to(dtype=dtype).requires_grad_(True)

    y = norm(x)
    assert y.dtype == dtype
    assert torch.isfinite(y).all()

    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert norm.weight.grad is not None and torch.isfinite(norm.weight.grad).all()


def test_swiglu_closed_form_equivalence_and_backward() -> None:
    torch.manual_seed(2)
    ffn = SwiGLU(d_model=32, d_ff=96, dropout=0.0, bias=False)
    x = torch.randn(3, 12, 32, requires_grad=True)

    y = ffn(x)
    assert y.shape == (3, 12, 32)

    # Explicit mathematical formula: ((x W_g^T * sigmoid(x W_g^T)) * (x W_u^T)) W_d^T
    gate_proj = x @ ffn.w_gate.weight.t()
    up_proj = x @ ffn.w_up.weight.t()
    swish_gate = gate_proj * torch.sigmoid(gate_proj)
    expected = (swish_gate * up_proj) @ ffn.w_down.weight.t()

    assert torch.allclose(y, expected, atol=1e-6)

    y.pow(2).mean().backward()
    assert x.grad is not None
    assert ffn.w_gate.weight.grad is not None
    assert ffn.w_up.weight.grad is not None
    assert ffn.w_down.weight.grad is not None


def test_rope_orthogonality_and_relative_position_invariance() -> None:
    torch.manual_seed(3)
    dim = 64
    rope = RotaryEmbedding(dim=dim, max_seq_len=128, theta=10000.0)

    # 1. Orthogonality in SO(d): ||R_m x||_2 == ||x||_2
    x = torch.randn(2, 4, 32, dim)
    x_rot = rope(x, start_pos=0)
    assert torch.allclose(
        x.norm(dim=-1), x_rot.norm(dim=-1), atol=1e-5
    )

    # 2. Translation invariance of inner product: <R_{m+delta} q, R_{n+delta} k> == <R_m q, R_n k>
    q_vec = torch.randn(1, 1, 1, dim)
    k_vec = torch.randn(1, 1, 1, dim)

    m, n, delta = 19, 7, 35
    qm = rope(q_vec, start_pos=m)
    kn = rope(k_vec, start_pos=n)
    dot_base = (qm * kn).sum()

    qm_shift = rope(q_vec, start_pos=m + delta)
    kn_shift = rope(k_vec, start_pos=n + delta)
    dot_shifted = (qm_shift * kn_shift).sum()

    # And when shifted by -n: <R_{m-n} q, R_0 k> == <R_{m-n} q, k>
    q_rel = rope(q_vec, start_pos=m - n)
    dot_relative = (q_rel * k_vec).sum()

    assert torch.allclose(dot_base, dot_shifted, atol=1e-5)
    assert torch.allclose(dot_base, dot_relative, atol=1e-5)


def test_rope_kv_cache_offset_consistency_and_3d_support() -> None:
    torch.manual_seed(4)
    dim = 32
    seq_len = 24
    rope = RotaryEmbedding(dim=dim, max_seq_len=16)  # Also tests dynamic cache extension > 16

    # 4D standard multi-head tensor: (B, H, L, D)
    x_4d = torch.randn(2, 4, seq_len, dim)
    full_rot_4d = rope(x_4d, start_pos=0)

    for step in (0, 7, 15, 23):
        step_rot = rope(x_4d[:, :, step : step + 1, :], start_pos=step)
        assert torch.allclose(
            full_rot_4d[:, :, step : step + 1, :], step_rot, atol=1e-6
        )

    # 3D shared decoupled key tensor for DeepSeek-V2 MLA: (B, L, D_rope)
    k_3d = torch.randn(2, seq_len, dim)
    rot_3d = rope(k_3d, start_pos=0)
    rot_4d_equiv = rope(k_3d.unsqueeze(1), start_pos=0).squeeze(1)
    assert torch.allclose(rot_3d, rot_4d_equiv, atol=1e-6)
