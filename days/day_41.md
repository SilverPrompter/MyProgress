# Day 41 — Changing one thing at a time in my training loop

*December 29–30, 2026 (Tuesday into Wednesday) · About 1.5 hours, spread over long breaks · Cards: 3 right, 3 shaky of 6*

---

## Lab: what depends on what

I changed one line of my training loop at a time, predicted what the loss would do, then ran it. [Results table](../builds/06-autograd)

- **No `backwards()`:** the loss stays at 9. The update lines still run, but they subtract 0.
- **w frozen:** the loss still falls, only slower, because b can do the job alone.
- **Input of 0:** w can't learn, because its gradient is multiplied by the input. b still can.
- **w starting too high:** the gradient turns positive and w goes down.

**A parameter changes only if it has an update line and a gradient that isn't 0.**

## Rules to remember

- **Loss:** how wrong the prediction is. **Backwards:** which way each parameter should move, and how strongly. **Update:** moves them.
- **Too low or too high?** Ask that first. It tells me which way w has to move, and the gradient has the opposite sign.
- **Multiplying by 0 cuts a parameter off. Adding 0 doesn't.**
- **The power rule:** for y = aⁿ, dy/da = n · aⁿ⁻¹. For a³ at a = −2, that's 3 · 4 = 12.
- **Compare with 1:** ln of a number above 1 is positive, and below 1 is negative.

## Cards

- **Right:** softmax by hand, one neuron by hand (missed twice last week), the gradient as a list
- **Shaky:** what the loss step does, the power rule, why ln(4) is positive

## Rust

Saving and loading data: `serde` and `serde_json`, `Result`, the `?` operator, the `From` trait and match guards.

## Fuzzy

The sign of the gradient. I get the direction right, then flip the sign.

## Next

Python rep, exponents and logs, and LeetCode. Then training on more than one example.
