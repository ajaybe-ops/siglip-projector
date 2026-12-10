"""Standalone Vision-Language projection head: frozen SigLIP -> frozen text LLM.

Maps vision features of shape [batch, num_patches, v_dim] into the LLM's
embedding space, [batch, num_patches, llm_dim], with a 2-layer MLP:

    Linear(v_dim, int_dim) -> GELU -> Linear(int_dim, llm_dim)

Both encoders are frozen; only this module is trained.
"""

from __future__ import annotations

import torch
import torch.nn as nn

__all__ = ["SigLIPProjector"]


class SigLIPProjector(nn.Module):
    """2-layer MLP projector bridging SigLIP and a text-only LLM.

    Args:
        v_dim: Vision encoder hidden size (SigLIP SO400M uses 1152).
        llm_dim: Target LLM hidden size (e.g. 4096).
        int_dim: Hidden width of the projector's single intermediate layer.
    """

    def __init__(
        self,
        v_dim: int = 1152,
        llm_dim: int = 4096,
        int_dim: int = 4096,
    ) -> None:
        super().__init__()
        if min(v_dim, llm_dim, int_dim) <= 0:
            raise ValueError(
                f"all dimensions must be positive, got "
                f"v_dim={v_dim}, llm_dim={llm_dim}, int_dim={int_dim}"
            )

        self.v_dim = v_dim
        self.llm_dim = llm_dim
        self.int_dim = int_dim

        self.linear1 = nn.Linear(v_dim, int_dim)
        self.gelu = nn.GELU()
        self.linear2 = nn.Linear(int_dim, llm_dim)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """Normal(0, 0.02) weights, zero bias (Transformer-style init)."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project vision features into LLM space.

        Args:
            x: Tensor of shape [batch, num_patches, v_dim].

        Returns:
            Tensor of shape [batch, num_patches, llm_dim].
        """
        if x.dim() != 3:
            raise ValueError(
                f"expected a 3-D tensor [batch, num_patches, v_dim], "
                f"got shape {tuple(x.shape)}"
            )
        if x.size(-1) != self.v_dim:
            raise ValueError(
                f"expected last dim == v_dim ({self.v_dim}), got {x.size(-1)}"
            )
        return self.linear2(self.gelu(self.linear1(x)))

    def extra_repr(self) -> str:
        return (
            f"v_dim={self.v_dim}, int_dim={self.int_dim}, "
            f"llm_dim={self.llm_dim}"
        )


if __name__ == "__main__":
    torch.manual_seed(0)

    BATCH, PATCHES, V_DIM, LLM_DIM = 2, 729, 1152, 4096

    # Simulate the frozen SigLIP output: detached, no grad into the encoder.
    vision_features = torch.randn(BATCH, PATCHES, V_DIM)

    projector = SigLIPProjector(v_dim=V_DIM, llm_dim=LLM_DIM)
    projected = projector(vision_features)

    n_params = sum(p.numel() for p in projector.parameters())

    print(projector)
    print(f"input          : {tuple(vision_features.shape)}")
    print(f"output         : {tuple(projected.shape)}")
    print(f"trainable params: {n_params:,}")

    assert projected.shape == (BATCH, PATCHES, LLM_DIM), (
        f"unexpected output shape {tuple(projected.shape)}"
    )
    print("shape check passed: (2, 729, 1152) -> (2, 729, 4096)")
