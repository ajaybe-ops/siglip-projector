# siglip-projector

Standalone Vision-Language projection head that maps frozen **SigLIP** vision
features into a frozen text-only **LLM**'s embedding space.

```
[batch, num_patches, v_dim]  --Linear(v_dim,int_dim)--> GELU --Linear(int_dim,llm_dim)-->  [batch, num_patches, llm_dim]
```

- `projection_head.py` — `SigLIPProjector` (`nn.Module`), sigmoid-free 2-layer MLP with GELU,
  `normal_(0, 0.02)` weights and zero biases. No flattening/pooling: `nn.Linear` acts on the
  feature dim, so token structure is preserved.
- `test_projection.py` — pytest suite: output shape, configurable dims, gradient flow from a
  detached (frozen-encoder) input, param count, initialization, input validation.
- `train_stub.py` — minimal MSE alignment loop with an AdamW optimizer over **projector
  parameters only**; the frozen encoders are simulated by simply not existing.

## Defaults

| Symbol | Value | Meaning |
|---|---|---|
| `v_dim` | 1152 | SigLIP SO400M hidden size |
| `int_dim` | 4096 | projector intermediate width |
| `llm_dim` | 4096 | target LLM hidden size |
| `num_patches` | 729 | 27x27 patches (SO400M-384, patch 14) |

Total trainable parameters: 21,504,000.

## Usage

```python
import torch
from projection_head import SigLIPProjector

projector = SigLIPProjector(v_dim=1152, llm_dim=4096, int_dim=4096)
vision = torch.randn(2, 729, 1152)          # frozen SigLIP output, detached
projected = projector(vision)                # (2, 729, 4096)
```

## Verify

```bash
python projection_head.py     # smoke test, asserts (2, 729, 1152) -> (2, 729, 4096)
python -m pytest -q           # 9 tests
python train_stub.py          # dummy MSE loop, projector-only updates
```

Requires Python 3.10+ and PyTorch 2.x. No model weights are downloaded; everything runs on
random tensors.
