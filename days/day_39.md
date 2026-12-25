# Day 39 — Subtraction and the power rule in my autograd engine

*December 25, 2026 (Friday) · About 3 hours · Cards: 3 right, 2 shaky, 1 miss of 6*

---

## Build: `a - b` and `a ** n`

**Subtraction** needs no new gradient rule: a − b = a + (−1) · b.

**Power** does. The power rule: for y = aⁿ, ∂y/∂a = n · aⁿ⁻¹. For a = 2 and n = 3 that's 3 · 2² = 12, and my engine agreed.

```python
err = pred - Value(10)
loss = err ** 2
```

The training output is identical to yesterday's, which proves I changed how the code is written without changing what it does. [Code](../builds/06-autograd)

**Bugs I fixed:**

- `__sub__` gave the right value but gradients of 0, because the engine had no rule for `'-'`
- `self ** n` inside `__pow__`, which would call itself forever
- `(self)` instead of `(self,)`: a one-item tuple needs the comma
- `** self.n - 1` instead of `** (self.n - 1)`: Python does the power first

---

## Debugging a training loop

The loss grew on every step. One gradient was never reset (I found that one), and the update used `+` instead of `-` (found with help).

**The gradient points in the direction that makes the loss go up, so training subtracts it.** If the loss grows at every learning rate, the steps are going the wrong way.

---

## Cards

- **Right:** rejecting lists of different lengths, layer shapes, how Python runs `a + b`
- **Shaky:** the training steps, one layer by hand (added the bias twice)
- **Missed:** the gradient is the list of **all** the partial derivatives, one per weight

**A silent wrong answer is worse than a crash.** Without a length check, a shorter first list gives a wrong total and no error.

## Math: exponents and logs

- b⁻ⁿ = 1 / bⁿ, so 2⁻⁴ = 1/16
- **The log's answer is always the exponent:** ln(0.3) = −1.20 means e^(−1.20) = 0.3
- To estimate a log, write the powers just below and above. log₂(100) is between 6 and 7

## Python and Rust

- **Python rep:** counting items into a dictionary, from a blank file. First clean run.
- **Rust (night of Dec 24):** split structs, enums, functions and tests into separate files. The program gives exactly the same result as before.

## Clicked / fuzzy

**Clearer:** most of today's material, with more focus.
**Fuzzy:** what depends on what in the training loop, and what happens if I change one piece.

## Next

Saturday: Week Test. Monday: a "change one thing" lab with my own training loop.
