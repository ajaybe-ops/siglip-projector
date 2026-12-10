"""Minimal training scaffold for the projection head (encoders are frozen).

The frozen SigLIP and LLM are never defined here: "freezing" is simulated by
omitting them entirely and feeding in pre-computed feature tensors. Only the
projector parameters end up in the optimizer.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from projection_head import SigLIPProjector

V_DIM = 1152
LLM_DIM = 4096
BATCH = 2
PATCHES = 729
STEPS = 50
LOG_EVERY = 10
LR = 1e-3


def make_dummy_batch(
    batch: int = BATCH,
    patches: int = PATCHES,
    v_dim: int = V_DIM,
    llm_dim: int = LLM_DIM,
    seed: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stand-ins for frozen encoder outputs.

    Returns:
        visual_features: [batch, patches, v_dim], detached (no encoder graph).
        text_embeddings: [batch, patches, llm_dim], the MSE regression target.
    """
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    visual = torch.randn(batch, patches, v_dim, generator=generator).detach()
    text = torch.randn(batch, patches, llm_dim, generator=generator)
    return visual, text


def build_optimizer(projector: SigLIPProjector, lr: float = LR) -> torch.optim.Optimizer:
    """AdamW over projector params only (encoders are not part of this module)."""
    optimizer = torch.optim.AdamW(projector.parameters(), lr=lr)
    return optimizer


def train(num_steps: int = STEPS, seed: int = 0) -> list[float]:
    """Run the minimal alignment loop and return the per-step losses."""
    torch.manual_seed(seed)

    projector = SigLIPProjector(v_dim=V_DIM, llm_dim=LLM_DIM)
    projector.train()
    optimizer = build_optimizer(projector)

    # Guard rail: nothing but projector tensors may be updated.
    trainable = {id(p) for p in projector.parameters()}
    for group in optimizer.param_groups:
        assert all(id(p) in trainable for p in group["params"])

    losses: list[float] = []

    for step in range(1, num_steps + 1):
        visual, text = make_dummy_batch(seed=seed + step)

        projected = projector(visual)          # [B, N, llm_dim]
        loss = F.mse_loss(projected, text)     # align to text embedding space

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        if step % LOG_EVERY == 0 or step == 1:
            print(f"step {step:04d} | mse {loss.item():.6f}")

    return losses


if __name__ == "__main__":
    losses = train()
    print(
        f"first loss {losses[0]:.6f} -> last loss {losses[-1]:.6f} "
        f"({len(losses)} steps, projector-only update)"
    )
