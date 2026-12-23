# Day 36 — My engine said 8. The answer was 4.

*December 22, 2026 (Tuesday) · Cafe · Slept ok, coffee · Cards 42% (5/12, none fully wrong) · Autograd part 4 fixed and tested · First LeetCode drill of the new schedule*

---

## Cards

| Right | Shaky |
|---|---|
| cross-entropy, how `+` finds `__add__`, `cart_total` (multiply-then-add loop), **update rule**, `return` inside the loop | log bases, layer by hand, linear projection, grads, visit order, logits, rows and columns |

- **No correct answer, no loss.** A deployed model stops at the probabilities. The loss only exists in training, because it needs the right answer to compare with.
- **Two slips to watch:** stopping one step early, and giving a box's value when the question asks for its grad.

---

## What a grad is asking

> **When I push this box, how many times bigger is the answer's move?**

Push `a` by 0.1 in `y = a + a` and y moves 0.2, which is 2 times the push. So the grad is 2.

---

## Build: a box used twice

With `a = w * x` and `y = a + a` (w = 3, x = 2), I worked out by hand that w's grad is **4**. My engine said **8**, with no error.

`y` has `a` as a parent twice, so `visit` put `a` in the list twice, and it handed its grad to w and x twice. The fix: only visit a box that isn't in the list yet.

```python
def visit(box,order):
    if box not in order:
        for p in box.parents:
            visit(p,order)
        order.append(box)
```

| Box | Before | After | By hand |
|---|---|---|---|
| a | 2 | 2 | 2 |
| w | 8 | **4** | 4 |
| x | 12 | **6** | 6 |

6 tests pass, including this case. [Code and README](../builds/06-autograd)

---

## Math fluency

- **A log is "how many steps and a bit."** log₂(10): three full ×2 steps gets to 8, plus part of another, so 3.32.
- Flip the number and its log flips sign: log₂(1000) ≈ 9.97, log₂(1/1000) ≈ −9.97.
- Any base: log_b(x) = ln(x) ÷ ln(b). Number on top, base on the bottom.
- **Height vs. tilt:** height is the loss, tilt is the slope. The update rule only uses the tilt, so a model can have a high loss and still not move.

---

## LeetCode 387: first unique character

Pattern: **hash-map counting**. Pass 1 tallies every letter; pass 2 walks the positions and returns the first one with a tally of 1. The **tally** says when to stop; the **position** is what gets returned. [Solution](../drills/leetcode/first_unique_char.py)

---

## Rust (Monday night, OS project)

`impl` blocks, methods on structs, and tests. An `impl` block holds the methods that work on a struct; Python keeps the data and the methods together in one class.

---

## Clicked / still fuzzy

- **Clicked:** what the grad is asking, once it was one direct sentence.
- **Still fuzzy:** why the gradient got added twice when a parent is used twice. Making progress.

## Next

Re-check the double-gradient idea on a new graph, then use the engine to **train a neuron**.
