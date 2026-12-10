"""Fusion layer: inject projected visual tokens into a text embedding sequence.

Strategy: LLaVA-style prefix concat. Projected visual tokens are prepended to the
frozen LLM's input embeddings, so the LLM receives a single ``inputs_embeds``
tensor of shape ``[B, Nv + T, D]`` plus a matching attention mask and
position ids. No vocabulary modification is involved: visual features never
pass through ``embed_tokens``.

    visual_tokens [B, Nv, D]  ──┐
                                ├── cat(dim=1) ──> fused [B, Nv + L_max, D]
    text_embeds   [B, T, D]   ──┘
"""

from __future__ import annotations

import torch

__all__ = ["fuse"]


def fuse(
    visual_tokens: torch.Tensor,
    text_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prefix-concat visual tokens onto text embeddings.

    Text rows flagged as padding are dropped before fusion, so visual tokens are
    always immediately followed by real text. If samples have different text
    lengths, the result is right-padded to ``Nv + max(text_length)``: padded rows
    are zeros, ``fused_mask`` is 0 there, and ``position_ids`` is 0 there.

    Args:
        visual_tokens: Projector output, ``[B, Nv, D]``. ``Nv`` may differ per
            call, but must match ``D`` of ``text_embeds``.
        text_embeds: Frozen LLM token embeddings, ``[B, T, D]``.
        attention_mask: Optional ``[B, T]`` mask, 1 = real token, 0 = padding.
            Padding may be left, right, or arbitrary; ordering of real tokens is
            preserved. ``None`` means every text position is real.

    Returns:
        tuple of
            fused_embeds: ``[B, Nv + L_max, D]``, directly usable as
                ``inputs_embeds`` for a frozen LLM.
            fused_mask: ``[B, Nv + L_max]`` int64, 1 for visual + real text.
            position_ids: ``[B, Nv + L_max]`` int64, visual tokens get
                ``0..Nv-1``, text continues from ``Nv``.

    Raises:
        ValueError: on rank mismatch, batch mismatch, embedding-dim mismatch,
            device mismatch, or a malformed attention mask.
    """
    if visual_tokens.dim() != 3:
        raise ValueError(
            f"visual_tokens must be 3-D [B, Nv, D], got shape {tuple(visual_tokens.shape)}"
        )
    if text_embeds.dim() != 3:
        raise ValueError(
            f"text_embeds must be 3-D [B, T, D], got shape {tuple(text_embeds.shape)}"
        )
    if visual_tokens.size(0) != text_embeds.size(0):
        raise ValueError(
            f"batch mismatch: visual={visual_tokens.size(0)}, text={text_embeds.size(0)}"
        )
    if visual_tokens.size(-1) != text_embeds.size(-1):
        raise ValueError(
            f"embedding-dim mismatch: visual={visual_tokens.size(-1)}, "
            f"text={text_embeds.size(-1)}"
        )
    if visual_tokens.device != text_embeds.device:
        raise ValueError(
            f"device mismatch: visual={visual_tokens.device}, text={text_embeds.device}"
        )
    if visual_tokens.dtype != text_embeds.dtype:
        raise ValueError(
            f"dtype mismatch: visual={visual_tokens.dtype}, text={text_embeds.dtype}"
        )

    batch, num_visual, dim = visual_tokens.shape
    seq_len = text_embeds.size(1)

    if attention_mask is None:
        keep = torch.ones(
            batch, seq_len, dtype=torch.bool, device=text_embeds.device
        )
    else:
        if attention_mask.shape != (batch, seq_len):
            raise ValueError(
                f"attention_mask must be [{batch}, {seq_len}], "
                f"got {tuple(attention_mask.shape)}"
            )
        keep = attention_mask.to(
            device=text_embeds.device, dtype=torch.bool
        )

    lengths = keep.sum(dim=1)  # [B]
    max_text_len = int(lengths.max().item()) if batch else 0
    total = num_visual + max_text_len

    # Fast path: every text position is real, so a plain concat is exact.
    if bool(keep.all()):
        fused = torch.cat((visual_tokens, text_embeds), dim=1)
        fused_mask = keep.new_ones(batch, total, dtype=torch.long)
        positions = torch.arange(total, device=text_embeds.device)
        position_ids = positions.unsqueeze(0).expand(batch, total).contiguous()
        return fused, fused_mask, position_ids

    fused = visual_tokens.new_zeros(batch, total, dim)
    fused_mask = torch.zeros(batch, total, dtype=torch.long, device=text_embeds.device)
    position_ids = torch.zeros(batch, total, dtype=torch.long, device=text_embeds.device)

    for i in range(batch):
        real = keep[i].nonzero(as_tuple=False).flatten()
        text_len = int(real.numel())
        fused[i, :num_visual] = visual_tokens[i]
        if text_len:
            fused[i, num_visual : num_visual + text_len] = text_embeds[i].index_select(
                0, real
            )
        fused_mask[i, : num_visual + text_len] = 1
        position_ids[i, : num_visual + text_len] = torch.arange(
            num_visual + text_len, device=text_embeds.device
        )

    return fused, fused_mask, position_ids


if __name__ == "__main__":
    torch.manual_seed(0)

    NV, T, D = 729, 20, 4096
    visual_tokens = torch.randn(1, NV, D)
    text_embeds = torch.randn(1, T, D)

    fused, mask, position_ids = fuse(visual_tokens, text_embeds)

    print(f"visual   : {tuple(visual_tokens.shape)}")
    print(f"text     : {tuple(text_embeds.shape)}")
    print(f"fused    : {tuple(fused.shape)}")
    print(f"mask sum : {mask.sum(dim=1).tolist()} (expected [{NV + T}])")
    print(f"positions: {position_ids[0, :3].tolist()} ... {position_ids[0, -3:].tolist()}")

    assert fused.shape == (1, NV + T, D)
    assert mask.sum().item() == NV + T
    assert torch.equal(fused[0, :NV], visual_tokens[0])
    assert torch.equal(fused[0, NV:], text_embeds[0])

    # Ragged batch: text lengths 20 and 12 -> right-padded after fusion.
    padded_text = torch.randn(2, T, D)
    padded_mask = torch.ones(2, T, dtype=torch.long)
    padded_mask[1, 12:] = 0
    fused_b, mask_b, pos_b = fuse(torch.randn(2, NV, D), padded_text, padded_mask)
    last_valid = int(mask_b[1].sum().item()) - 1

    print(f"\nragged fused: {tuple(fused_b.shape)}")
    print(f"ragged sums : {mask_b.sum(dim=1).tolist()} (expected [{NV + T}, {NV + 12}])")
    print(
        f"ragged pos  : {pos_b[1, last_valid].item()} at slot {last_valid} "
        f"(expected {NV + 11}); padded slot holds {pos_b[1, -1].item()}"
    )

    assert mask_b.sum(dim=1).tolist() == [NV + T, NV + 12]
    assert pos_b[1, last_valid].item() == NV + 11
    assert (fused_b[mask_b == 0] == 0).all()
    print("\nfusion checks passed")
