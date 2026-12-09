# Day 26

*December 8, 2026 · Step 5: the chain rule, from the top · Proved it with my own `slope()` · Started backprop by hand for one neuron*

---

## Review: 15 cards

**4 right (27%).** Fixed since last time: the neuron by hand (a negative bias pushes the number further down), cross-entropy (−ln of the correct answer's probability, with the minus flipping it positive), and two of the three Rust borrowing cards.

**Root cause found:** I was blending five things that sound alike. Side by side, with two weights:

| Name | What it is | Example |
|---|---|---|
| **Weight** | the knob's position | w₁ = 0, w₂ = 5 |
| **Loss** | how wrong: the height of the valley | 13 |
| **Slope** | one weight's sensitivity: how much the loss changes when you nudge it | −6, +4 |
| **Gradient** | **all the slopes together, as a list** | [−6, +4] |
| **Step** | how far each weight moves: −learning rate × slope | [+0.6, −0.4] |

Rust: **move** prevents double free · **one `&mut` at a time** prevents data races · **no dangling references** prevents use-after-free.

---

## ML step: the chain rule

A weight's effect reaches the loss through a chain of steps, and each step has its own local slope.

**Multiply along a path:** each step scales the nudge it receives.

```
w ──×3──→ u ──×2──→ L       nudge 0.1 → 0.3 → 0.6       slope = 3 × 2 = 6
```

**Add across paths:** if a weight reaches the loss by two routes, the routes' shares add up.

```
     ┌──×3──→ u ──×2──┐
w ───┤                 ├──→ L      slope = (3 × 2) + (4 × 1) = 10
     └──×4──→ v ──×1──┘
```

**Forward vs. backward:** data flows forward (inside-out in nested code). Slopes are computed backward, starting at the loss.

### Through a real neuron

```
INPUT 2   WEIGHT 1.5   BIAS 0   TARGET 1

w ──(× input)──→ z = 3 ──(ReLU)──→ a = 3 ──((a − target)²)──→ L = 4
   local slope 2         local slope 1        local slope 2 × (3 − 1) = 4

slope of L with respect to w = 4 × 1 × 2 = 8
```

ReLU's local slope is **1 when it's on and 0 when it's off**, so a neuron that's off passes no signal back. That's also why an on/off switch can't be trained: its slope is 0 everywhere.

---

## Python

**Chain-rule check:** with my own `slope()`, the whole chain `times2(times3(x))` and the product of its links both gave **5.99999999998**. The chain rule holds.

**`builds/05-chain/` (in progress):** `neuron_loss(w)` runs the neuron forward (4 at w = 1.5), and `slope(neuron_loss, 1.5)` measures **7.99999999999**, matching the chain-rule calculation of 8. Next: `chain_slope(w)`, which computes the 8 exactly by multiplying the three local slopes.

Python lessons along the way:
- `^` isn't a power in Python (`**` is).
- Functions can **read** top-level (global) variables.
- Pass a function **by name, without parentheses**, when another function needs the recipe rather than the result.

## Checkpoint (Dec 9)

Keep learning math on the fly. Steps 1–4 and half of step 5 took 7 sessions, math detours were small, and most misses came from look-alike terms and Python mechanics, not from math.

## Next

- Finish `05-chain`: `chain_slope(w)`, then test at w = −1 (ReLU off)
- Rust 4.3 (slices)
