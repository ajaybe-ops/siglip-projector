"""End-to-end integration stub: visual features -> projector -> fuse -> MSE.

Proves the projector and fusion layer compose, with gradients from the fused
LLM-facing tensor reaching every projector parameter. The frozen SigLIP and LLM
still do not exist here: their outputs are dummy tensors.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from fusion import fuse
from projection_head import SigLIPProjector

V_DIM = 1152
LLM_DIM = 4096
NUM_PATCHES = 729
TEXT_LEN = 20
BATCH = 2
LR = 1e-3


def make_batch(
    batch: int = BATCH,
    num_patches: int = NUM_PATCHES,
    text_len: int = TEXT_LEN,
    v_dim: int = V_DIM,
    llm_dim: int = LLM_DIM,
    ragged: bool = True,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Dummy encoder outputs: vision features, text embeddings, text mask."""
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    visual_features = torch.randn(
        batch, num_patches, v_dim, generator=generator
    ).detach()
    text_embeds = torch.randn(batch, text_len, llm_dim, generator=generator)

    if not ragged:
        return visual_features, text_embeds, None

    mask = torch.ones(batch, text_len, dtype=torch.long)
    mask[1, text_len - 4 :] = 0  # simulate one shorter prompt
    return visual_features, text_embeds, mask


def run_step(
    projector: SigLIPProjector,
    visual_features: torch.Tensor,
    text_embeds: torch.Tensor,
    text_mask: torch.Tensor | None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One forward pass: project, fuse, compare against a dummy LLM target."""
    projected = projector(visual_features)
    fused, fused_mask, _ = fuse(projected, text_embeds, text_mask)

    target = torch.randn(fused.shape, generator=generator)
    mse = F.mse_loss(fused[fused_mask.bool()], target[fused_mask.bool()])
    return mse, fused


def train(
    num_steps: int = 10,
    lr: float = LR,
    seed: int = 0,
) -> list[float]:
    """Minimal loop; only projector parameters are optimized (fusion has none)."""
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)

    projector = SigLIPProjector(v_dim=V_DIM, llm_dim=LLM_DIM)
    projector.train()
    optimizer = torch.optim.AdamW(projector.parameters(), lr=lr)

    trainable = {id(p) for p in projector.parameters()}
    for group in optimizer.param_groups:
        assert all(id(p) in trainable for p in group["params"])

    losses: list[float] = []

    for step in range(1, num_steps + 1):
        visual, text, text_mask = make_batch(seed=seed + step)
        mse, fused = run_step(projector, visual, text, text_mask, generator)

        optimizer.zero_grad(set_to_none=True)
        mse.backward()

        for name, param in projector.named_parameters():
            assert param.grad is not None, f"step {step}: {name} got no gradient"
            assert param.grad.abs().sum() > 0, f"step {step}: {name} grad is zero"

        optimizer.step()
        losses.append(mse.item())
        print(
            f"step {step:03d} | mse {mse.item():.6f} | "
            f"fused {tuple(fused.shape)} | mask {fused.shape[1]} tokens"
        )

    return losses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--lr", type=float, default=LR)
    args = parser.parse_args()

    losses = train(num_steps=args.steps, lr=args.lr)
    print(
        f"\nfirst {losses[0]:.6f} -> last {losses[-1]:.6f} "
        f"({len(losses)} steps; grads reached the projector every step)"
    )


if __name__ == "__main__":
    main()
