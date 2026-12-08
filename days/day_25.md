# Day 25

*December 7, 2026 · Short late-night session after a full day of AWS practice questions · Step 5 begins: the chain rule*

---

## AWS

Most of the day went to AWS Machine Learning Engineer practice questions.

## Review: 4 cards (stopped early, tired)

- **Derivative = sensitivity:** how much the loss changes when you nudge a weight. Not the step itself.
- **Why the update subtracts:** the slope points uphill, so subtracting walks downhill from either side.
- **The gradient** = every weight's slope together. Nudging is the *numerical method* for getting it (2 runs per weight); backprop gets them all in one backward pass.
- Neuron by hand: 3×(−1) + 1×2 = −1, then **−1 + (−0.5) = −1.5** → ReLU → 0. A negative bias pushes the number further down.

## ML step: the chain rule (part 1)

A weight's effect on the loss travels through a chain of steps. **When one step feeds the next, their slopes multiply:**

```
        u = 3 × w           L = 2 × u
  w  ───────────→  u  ───────────→  L
     slope 3            slope 2

nudge w by 0.1 → u moves 0.3 → L moves 0.6
slope of L with respect to w = 3 × 2 = 6
```

Slopes 4 and 5 → 20. Each step only needs its **own** slope, so backprop starts at the loss, walks backward, and multiplies, getting every weight's slope in **one pass**.

## Next

- Python check: prove the chain rule with my own `slope()` (whole chain's slope vs. the product of each link's slope)
- Step 5 continues: the chain rule through a real neuron (multiply, add bias, ReLU)
- Rust 4.3
