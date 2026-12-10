"""Tests for the visual/text fusion layer (LLaVA-style prefix concat)."""

from __future__ import annotations

import pytest
import torch

from fusion import fuse
from projection_head import SigLIPProjector

NV = 729
T = 20
D = 4096


def test_fused_shape() -> None:
    """Output is [B, Nv + T, D] with a fully-valid mask."""
    visual = torch.randn(1, NV, D)
    text = torch.randn(1, T, D)

    fused, mask, pos = fuse(visual, text)

    assert fused.shape == (1, NV + T, D)
    assert mask.shape == (1, NV + T)
    assert pos.shape == (1, NV + T)
    assert mask.dtype == torch.long
    assert pos.dtype == torch.long
    assert mask.sum().item() == NV + T


def test_visual_positions_preserved() -> None:
    """Visual tokens occupy the prefix untouched, bit for bit."""
    visual = torch.randn(2, NV, D)
    text = torch.randn(2, T, D)

    fused, _, _ = fuse(visual, text)

    for i in range(2):
        assert torch.equal(fused[i, :NV], visual[i])


def test_text_survives_at_expected_positions() -> None:
    """Text embeddings follow the visual prefix in their original order."""
    text = torch.randn(2, T, D)
    fused, _, pos = fuse(torch.randn(2, NV, D), text)

    for i in range(2):
        assert torch.equal(fused[i, NV : NV + T], text[i])

    # Visual gets 0..Nv-1, text continues at Nv.
    assert pos[0, 0].item() == 0
    assert pos[0, NV - 1].item() == NV - 1
    assert pos[0, NV].item() == NV
    assert pos[0, NV + T - 1].item() == NV + T - 1


def test_fusion_does_not_mutate_inputs() -> None:
    """fuse() must be a pure function of its arguments."""
    visual = torch.randn(1, NV, D)
    text = torch.randn(1, T, D)
    visual_ref = visual.clone()
    text_ref = text.clone()

    fuse(visual, text)

    assert torch.equal(visual, visual_ref)
    assert torch.equal(text, text_ref)


def test_ragged_batch_padding() -> None:
    """Different text lengths are right-padded after fusion; pad rows are zero."""
    text = torch.randn(2, T, D)
    mask = torch.ones(2, T, dtype=torch.long)
    mask[1, 12:] = 0  # sample 1 has 12 real text tokens

    fused, fused_mask, pos = fuse(torch.randn(2, NV, D), text, mask)

    assert fused.shape == (2, NV + T, D)
    assert fused_mask.sum(dim=1).tolist() == [NV + T, NV + 12]
    assert pos[1, NV + 11].item() == NV + 11
    assert (fused[fused_mask == 0] == 0).all()
    # Real text of the short sample lands immediately after the visual prefix.
    assert torch.equal(fused[1, NV : NV + 12], text[1, :12])


def test_left_padding_is_trimmed_not_concatenated() -> None:
    """Left-padded text keeps visual-then-text order, no pads in between."""
    text = torch.randn(1, T, D)
    mask = torch.ones(1, T, dtype=torch.long)
    mask[0, :8] = 0  # first 8 positions are padding

    fused, fused_mask, pos = fuse(torch.randn(1, NV, D), text, mask)

    assert fused.shape == (1, NV + 12, D)
    assert fused_mask.sum().item() == NV + 12
    assert torch.equal(fused[0, NV:], text[0, 8:])
    assert pos[0, NV:].tolist() == list(range(NV, NV + 12))


def test_interior_padding_order_is_preserved() -> None:
    """Arbitrary padding holes are dropped without reordering real tokens."""
    text = torch.randn(1, 6, 4)
    mask = torch.tensor([[1, 0, 1, 0, 1, 1]])
    visual = torch.randn(1, 3, 4)

    fused, fused_mask, _ = fuse(visual, text, mask)

    assert fused.shape == (1, 3 + 4, 4)
    assert fused_mask.sum().item() == 7
    expected_text = text[0][mask[0].bool()]
    assert torch.equal(fused[0, 3:], expected_text)


def test_empty_text_is_visual_only() -> None:
    """A sample with no real text still yields the visual prefix."""
    fused, mask, pos = fuse(torch.randn(1, 5, 4), torch.randn(1, 0, 4))
    assert fused.shape == (1, 5, 4)
    assert mask.sum().item() == 5
    assert pos[0].tolist() == [0, 1, 2, 3, 4]


def test_gradients_flow_projector_to_fusion() -> None:
    """projector -> fuse -> loss reaches every projector parameter."""
    torch.manual_seed(0)
    projector = SigLIPProjector(v_dim=8, llm_dim=16, int_dim=32)
    visual_features = torch.randn(2, 5, 8)
    text_embeds = torch.randn(2, 4, 16)

    projected = projector(visual_features)
    fused, fused_mask, _ = fuse(projected, text_embeds)
    assert fused.shape == (2, 9, 16)

    fused[0, :5].sum().backward()

    for name, param in projector.named_parameters():
        assert param.grad is not None, f"{name} got no gradient"
        assert param.grad.abs().sum() > 0, f"{name} gradient is all zeros"
    assert visual_features.grad is None


def test_gradients_flow_with_padding() -> None:
    """Padding path keeps the graph intact (index_select, not detach)."""
    torch.manual_seed(0)
    projector = SigLIPProjector(v_dim=8, llm_dim=16, int_dim=32)
    visual_features = torch.randn(1, 5, 8)
    text_embeds = torch.randn(1, 6, 16)
    mask = torch.tensor([[1, 1, 1, 1, 0, 0]])

    fused, _, _ = fuse(projector(visual_features), text_embeds, mask)
    fused[0, :5].sum().backward()

    for name, param in projector.named_parameters():
        assert param.grad is not None
        assert param.grad.abs().sum() > 0, f"{name} gradient is all zeros"


def test_text_gradient_reaches_embeddings() -> None:
    """Gradients also flow back into the (dummy) text embedding tensor."""
    text = torch.randn(1, 4, 8, requires_grad=True)
    fused, _, _ = fuse(torch.randn(1, 3, 8), text)
    fused.sum().backward()

    assert text.grad is not None
    assert torch.equal(text.grad, torch.ones_like(text))


def test_output_dtype_and_device_preserved() -> None:
    """Fused output inherits dtype/device from the inputs."""
    fused, mask, pos = fuse(torch.randn(1, 4, 8), torch.randn(1, 3, 8))
    assert fused.dtype == torch.float32
    assert fused.device == torch.device("cpu")
    assert mask.device == fused.device and pos.device == fused.device


@pytest.mark.parametrize(
    ("visual_shape", "text_shape", "match"),
    [
        ((3, 8), (1, 4, 8), "3-D"),
        ((1, 3, 8), (4, 8), "3-D"),
        ((2, 3, 8), (1, 4, 8), "batch mismatch"),
        ((1, 3, 8), (1, 4, 16), "embedding-dim mismatch"),
    ],
)
def test_rejects_invalid_inputs(
    visual_shape: tuple[int, ...],
    text_shape: tuple[int, ...],
    match: str,
) -> None:
    """Bad shapes fail loudly instead of silently broadcasting."""
    with pytest.raises(ValueError, match=match):
        fuse(torch.randn(*visual_shape), torch.randn(*text_shape))


def test_rejects_bad_mask_shape() -> None:
    """Mask must align with the text tensor."""
    with pytest.raises(ValueError, match="attention_mask"):
        fuse(torch.randn(2, 3, 8), torch.randn(2, 4, 8), torch.ones(2, 5))
