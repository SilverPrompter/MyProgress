# Attention Is All You Need, from scratch

The Transformer (Vaswani et al., 2017) built piece by piece in NumPy, one session at a time.

| File | What it builds |
|---|---|
| [`01_attention.py`](01_attention.py) | Scaled dot-product attention: Q, K, V, scores, softmax, weighted blend |
| [`02_MultiHEADEDattention.py`](02_MultiHEADEDattention.py) | Parallel heads, concatenation, output projection |
| [`03_positional_encoding.py`](03_positional_encoding.py) | Sine and cosine position encoding |
| [`04_encoder_block.py`](04_encoder_block.py) | Attention, feed-forward, residual connections, layer norm |
| [`05_transformer_encoder.py`](05_transformer_encoder.py) | Stacked blocks, each with its own weights |
| [`06_masked_attention.py`](06_masked_attention.py) | Decoder block: masked self-attention and cross-attention |
| [`07_loss.py`](07_loss.py) | Cross-entropy loss |

## What I checked

- **Attention ignores word order:** shuffled sentences gave identical vectors for each word. Positional encoding fixes it.
- **Causal masking works:** weights on future words are 0, and each row still adds up to 1.
- **It learns:** a tiny model trained from loss 1.45 to 0.001 ([Day 13 log](../../../days/day_13.md)).
