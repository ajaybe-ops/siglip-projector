"""Tests for the SigLIP -> LLM projection head."""

from __future__ import annotations

import pytest
import torch

from projection_head import SigLIPProjector

V_DIM = 1152
LLM_DIM = 4096
INT_DIM = 4096
BATCH = 2
PATCHES = 729

EXPECTED_PARAMS = V_DIM * INT_DIM + INT_DIM + INT_DIM * LLM_DIM + LLM_DIM


@pytest.fixture()
def projector() -> SigLIPProjector:
    torch.manual_seed(0)
    return SigLIPProjector(v_dim=V_DIM, llm_dim=LLM_DIM, int_dim=INT_DIM)


def test_output_shape(projector: SigLIPProjector) -> None:
    """Projected features must match the target LLM hidden size."""
    x = torch.randn(BATCH, PATCHES, V_DIM)
    with torch.no_grad():
        out = projector(x)

    assert out.shape == (BATCH, PATCHES, LLM_DIM)
    assert out.shape[-1] == projector.llm_dim
    assert out.shape[:2] == x.shape[:2]
    assert torch.isfinite(out).all()


@pytest.mark.parametrize(
    ("v_dim", "llm_dim", "int_dim", "batch", "patches"),
    [
        (8, 16, 32, 1, 3),  # tiny non-default dims
        (1152, 4096, 2048, 2, 729),  # lighter intermediate width
        (1024, 3200, 4096, 4, 196),  # arbitrary CLM dims
    ],
)
def test_output_shape_configurable(
    v_dim: int,
    llm_dim: int,
    int_dim: int,
    batch: int,
    patches: int,
) -> None:
    """The projector is dimension-agnostic and outputs [B, N, llm_dim]."""
    model = SigLIPProjector(v_dim=v_dim, llm_dim=llm_dim, int_dim=int_dim)
    x = torch.randn(batch, patches, v_dim)
    assert model(x).shape == (batch, patches, llm_dim)


def test_gradients_flow(projector: SigLIPProjector) -> None:
    """Loss on detached input must still yield grads on every projector param."""
    # Frozen encoder: the input is detached and carries no graph.
    x = torch.randn(BATCH, PATCHES, V_DIM, requires_grad=False)
    assert not x.requires_grad

    out = projector(x)
    target = torch.randn_like(out)
    loss = torch.nn.functional.mse_loss(out, target)
    loss.backward()

    for name, param in projector.named_parameters():
        assert param.requires_grad, f"{name} should be trainable"
        assert param.grad is not None, f"{name} received no gradient"
        assert param.grad.abs().sum() > 0, f"{name} gradient is all zeros"

    assert x.grad is None, "frozen input must not accumulate gradients"


def test_only_projector_is_trainable(projector: SigLIPProjector) -> None:
    """All projector params train; parameter count matches the expected MLP."""
    params = list(projector.parameters())
    assert len(params) == 4  # linear1.weight, linear1.bias, linear2.weight, linear2.bias
    assert all(p.requires_grad for p in params)
    assert sum(p.numel() for p in params) == EXPECTED_PARAMS == 21_504_000


def test_weights_initialized_zeros_bias(projector: SigLIPProjector) -> None:
    """Bias starts at zero; weights are normal(0, 0.02), not all-zero."""
    for linear in (projector.linear1, projector.linear2):
        assert linear.bias is not None
        assert torch.equal(linear.bias, torch.zeros_like(linear.bias))
        assert linear.weight.std() > 0.0
        assert torch.isfinite(linear.weight).all()


def test_rejects_wrong_rank(projector: SigLIPProjector) -> None:
    """Only [batch, num_patches, v_dim] is accepted."""
    with pytest.raises(ValueError, match="3-D"):
        projector(torch.randn(PATCHES, V_DIM))


def test_rejects_wrong_v_dim(projector: SigLIPProjector) -> None:
    """Mismatched vision width fails loudly instead of silently broadcasting."""
    with pytest.raises(ValueError, match="v_dim"):
        projector(torch.randn(BATCH, PATCHES, V_DIM + 1))
