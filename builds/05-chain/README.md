# 05 — Chain rule: backprop by hand for one neuron

Step 5 of the backprop path. One neuron, one weight, and its slope computed two ways.

```
w ──→ z = w × input + bias ──→ a = ReLU(z) ──→ L = (a − target)²
```

| Function | What it does |
|---|---|
| `neuron_loss(w)` | forward pass: weight → loss (squared error) |
| `slope(f, w)` | **measures** the slope by nudging: (f(w + h) − f(w − h)) / 2h |
| `chain_slope(w)` | **computes** the slope exactly with the chain rule: multiply the three local slopes |

The three links in `chain_slope`:

| Link | Local slope | Name in code |
|---|---|---|
| how z moves when w moves | the input | `dz_dw` |
| how a moves when z moves | 1 if z > 0, else 0 (ReLU's slope) | `x` |
| how L moves when a moves | 2 × (a − target) | `dl_da` |

## Results

| w | z | ReLU | Loss | Nudged slope | Chain-rule slope |
|---|---|---|---|---|---|
| 1.5 | 3 | on | 4.0 | 7.9999999999968985 | **8.0** (exact) |
| −1 | −2 | **off** | 1.0 | 0.0 | −0.0 (= 0) |

**At w = −1 the loss is 1 (still wrong) but the slope is 0:** a *dead ReLU*. The altitude is high, but the ground is flat, so gradient descent can't move. A different input (e.g. −3 → z = +3) or Leaky ReLU would bring the slope back.

Written by me on Day 28, guided line by line (I asked the questions). Bug I found after a hint ("one factor isn't a slope"): multiplied by `r` (the activation, a value) instead of `x` (ReLU's slope).
