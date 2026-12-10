# siglip-projector

Standalone Vision-Language projection head plus fusion layer that lets a frozen
**SigLIP** feed a frozen text-only **LLM** through `inputs_embeds`.

```
[batch, Nv, v_dim] --Linear(v_dim,int_dim)--> GELU --Linear(int_dim,llm_dim)--> [batch, Nv, llm_dim]
                                                                                     |
[text embeds: batch, T, llm_dim] ---------------------------------------- prefix concat --> [batch, Nv+T, llm_dim]
```

- `projection_head.py` — `SigLIPProjector` (`nn.Module`), 2-layer MLP with GELU,
  `normal_(0, 0.02)` weights and zero biases. No flattening/pooling: `nn.Linear` acts on the
  feature dim, so token structure is preserved.
- `fusion.py` — `fuse(visual_tokens, text_embeds, attention_mask)` → `(fused_embeds,
  fused_mask, position_ids)`. LLaVA-style prefix concat; visual tokens become positions
  `0..Nv-1` and text continues at `Nv`. No LLM vocabulary change, no `<image>` token.
- `test_projection.py` — pytest suite for the projector (shape, configurable dims, gradient
  flow from a detached input, param count, initialization, input validation).
- `test_fusion.py` — pytest suite for fusion: exact identity of both halves, ragged/left/
  interior padding, mask and position ids, and end-to-end `projector → fuse → loss` grads.
- `train_stub.py` — projector-only MSE alignment loop (encoders frozen by omission).
- `train_fusion_stub.py` — integration stub: `features → projector → fuse → MSE` against a
  dummy LLM-facing target, asserting grads reach the projector every step.

## Defaults

| Symbol | Value | Meaning |
|---|---|---|
| `v_dim` | 1152 | SigLIP SO400M hidden size |
| `int_dim` | 4096 | projector intermediate width |
| `llm_dim` | 4096 | target LLM hidden size |
| `Nv` | 729 | 27×27 patches (SO400M-384, patch 14) |
| `T` | 20 | dummy text length |
| fused len | 749 | `Nv + T` per sample |

Projector: 21,504,000 trainable parameters. Fusion: 0 (pure tensor surgery).

## Fusion contract

```python
fused, fused_mask, position_ids = fuse(projected, text_embeds, attention_mask)
# fused:        [B, Nv + L_max, 4096]  -> model(inputs_embeds=fused, attention_mask=fused_mask,
# position_ids: [B, Nv + L_max]           position_ids=position_ids)
# fused_mask:   [B, Nv + L_max], 1 = visual or real text, 0 = padding
```

Padding semantics: `attention_mask` covers **text only** (1 = real, 0 = pad; left, right or
interior). Padded text rows are dropped before fusion, so visual tokens are always followed
immediately by real text. Ragged batches are then right-padded to `Nv + max(L)`; padded rows
are zeros with mask 0 and position id 0. Passing no mask is the fast path — a single
`torch.cat` with `position_ids = arange(Nv + T)`.

## Usage

```python
import torch
from fusion import fuse
from projection_head import SigLIPProjector

projector = SigLIPProjector(v_dim=1152, llm_dim=4096, int_dim=4096)
vision = torch.randn(2, 729, 1152)          # frozen SigLIP output, detached
text = torch.randn(2, 20, 4096)             # frozen LLM get_input_embeddings()

projected = projector(vision)                # (2, 729, 4096)
fused, mask, pos = fuse(projected, text)     # (2, 749, 4096), (2, 749), (2, 749)
# llm(inputs_embeds=fused, attention_mask=mask, position_ids=pos)
```

## Verify

```bash
python projection_head.py        # (2, 729, 1152) -> (2, 729, 4096)
python fusion.py                 # (1, 729, 4096) + (1, 20, 4096) -> (1, 749, 4096)
python -m pytest -q              # 26 tests
python train_stub.py             # projector-only MSE loop
python train_fusion_stub.py      # projector -> fuse -> MSE, grads verified per step
```

Requires Python 3.10+ and PyTorch 2.x. No model weights are downloaded; everything runs on
random tensors.
