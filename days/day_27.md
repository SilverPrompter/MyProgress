# Day 27

*December 9, 2026 · Short day · Stopped the cards to master the five look-alikes: loss vs. slope, rebuilt with a picture, a table, a diagram and the formulas*

---

## Review: 1 card

**C123 (what a derivative is): wrong, 1 of 3 parts.** I called the slope "a measurement of the loss." That's the look-alike trap from Day 26, so I stopped the cards and asked to rebuild the concept until it sticks.

---

## Loss vs. slope

**The loss and the slope are two different measurements of the same spot.**

**Hiker in fog:**
- **weight** = where you're standing
- **loss** = your **altitude** (how bad)
- **slope** = the **tilt** of the ground under your feet (which way is downhill, and how steep)

**Physics:** the loss is like a position and the slope is like a velocity, measured per nudge of the weight instead of per second (dL/dw).

**Proof that they're different numbers.** Loss (w − 3)²:

| w | Loss (altitude) | Slope (tilt) | Which way to walk |
|---|---|---|---|
| 0 | **9** | **−6** | right (raise w) |
| 6 | **9** | **+6** | left (lower w) |
| 3 | 0 | 0 | stay put |

The loss is the same at w = 0 and w = 6, but the slopes are opposite. **The loss tells you how bad things are. The slope tells you which way to fix it.**

- **Sign = which way is uphill.** Training walks the other way. That's the minus in w − lr × slope.
- **Size = how steep it is here.** It's big far from the bottom and shrinks near it, so the steps shrink on their own.

---

## The look-alikes (now with cross-entropy)

Two weights, w₁ = 0 and w₂ = 5, on loss (w − 3)².

| Name | What it is | Hiker version | Example |
|---|---|---|---|
| **Weight** | a knob's position | where you're standing | w₁ = 0, w₂ = 5 |
| **Loss** | how wrong the model is: one number | your **altitude** | 13 (9 + 4) |
| **Cross-entropy** | **one formula for computing the loss** when the answer is a category: −ln(p of the correct answer) | how altitude is measured on a classification hill | cat 0.41, bird 2.41 |
| **Slope** | one weight's sensitivity: how much the loss changes when you nudge **that** weight | the **tilt** under your feet, in one direction | −6, +4 |
| **Gradient** | all the slopes together, as a list | the tilt in **every** direction at once | [−6, +4] |
| **Step** | how far each weight moves: −learning rate × slope | the stride you take downhill | [+0.6, −0.4] |

**What each one is NOT:**
- Cross-entropy isn't something separate from the loss. It's **how** the loss is computed.
- The slope isn't the loss: the tilt vs. the altitude.
- The gradient isn't one number. It's the list of slopes.
- The step isn't the slope. It's the slope × −lr.

---

## The training loop

```
            ┌──────────────────────────────────────────────┐
            ▼                                              │
  FORWARD   Weights            w₁ = 0, w₂ = 5              │  where you stand
  how bad?  Loss formula       (w − 3)² / cross-entropy    │  the altimeter
            Loss               13                          │  your altitude
  BACKWARD  Slope (per weight) −6, +4                      │  tilt under your feet
  which way Gradient           [−6, +4]                    │  tilt, all directions
            Step               −0.1 × gradient = [+0.6, −0.4]  your stride
            └──── new weights [0.6, 4.6], repeat ──────────┘
```

**The forward pass measures the altitude. The backward pass feels the tilt. The step walks against the tilt.**

---

## Formula sheet

**Loss formula**
```
Simple hill:     L(w) = (w − 3)²
Cross-entropy:   L = −ln(p_correct),   softmax: p_i = e^(s_i) / (e^(s_1) + e^(s_2) + …)
```

**Loss**
```
L = (0 − 3)² + (5 − 3)² = 9 + 4 = 13
```

**Slope**: dL/dw, "the change in L per change in w"
```
Exact:     dL/dw = 2(w − 3)          (chain rule: outside 2·(something) × inside 1)
Measured:  dL/dw ≈ (L(w + h) − L(w − h)) / 2h
w₁: −6     w₂: +4
```

**Gradient**
```
∇L = [∂L/∂w₁, ∂L/∂w₂] = [−6, +4]
```

**Step and update**
```
new_w = w − lr × slope
w₁: 0 − 0.1 × (−6) = 0.6        w₂: 5 − 0.1 × 4 = 4.6
New loss: (0.6 − 3)² + (4.6 − 3)² = 5.76 + 2.56 = 8.32   (was 13: it went downhill)
```

**One neuron (for `chain_slope`):** w → z = w·input + bias → a = ReLU(z) → L = (a − target)²
```
dL/dw = input × (1 if z > 0 else 0) × 2(a − target)
At w = 1.5, input 2, bias 0, target 1:  2 × 1 × 2(3 − 1) = 8
```

---

**Next:** three check questions on loss vs. slope, then the rest of the cards, then `chain_slope` (should come out to exactly 8), then Rust 4.3.
