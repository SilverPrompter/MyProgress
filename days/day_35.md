# Day 35 — One call fills every grad

*December 21, 2026 (Monday) · Cafe · Slept well, coffee · Cards 55% (6/11), my best card day yet · Autograd part 3 built and tested*

---

## Cards

| Right | Shaky | Wrong |
|---|---|---|
| softmax, struct `mut`, negative grads, **slope (graduated)**, the `@` error, chain rule | slice vs. index, log₂, ReLU vs. on/off switch, backprop vs. gradient descent | `weighted_score` (first try) |

- **Chain rule on a new graph:** top path ×3 → ×(−2) → ×0.5, bottom path ×1. A 0.1 nudge moves L by −0.3 + 0.1 = −0.2, so the slope is −2. Each link multiplies what the previous box handed it.
- **`weighted_score` bug:** my loop used `range(len(weights))`, where `weights` was a **global**, not the parameter. A 4-item test returned 6 instead of 10. Rule from now on: functions use their parameters, and every build ships with tests.
- **Log bases are unit conversions:** log_b(x) = ln(x) ÷ ln(b). log₂(1/8) = −2.079 ÷ 0.693 = −3. My −2.08 was ln, not log₂.
- **There's no nudging in real training.** Backprop computes every slope with the rules in one backward pass; gradient descent uses them to move the weights. Nudging only survives as a check.

---

## How `w * x` actually works

Python has a fixed table: `*` → `__mul__`, `+` → `__add__`, `@` → `__matmul__`. For `w * x` it takes `type(w)` (every object points to its class), finds `__mul__` there, and calls `Value.__mul__(w, x)`, with `self = w` and `other = x`. The method doesn't need to be told the operator: **the name is the operator**. The routing is built into Python; what `__mul__` does is up to whoever wrote the class. If the class has none → `TypeError: unsupported operand` (the same error I got using `@` on plain lists).

---

## Build: autograd part 3, automatic visit order

Before today I called `backwards_grad()` box by box, choosing the order by looking at the graph. Now:

```python
def visit(box,order):
    for p in box.parents:
        visit(p,order)
    order.append(box)
```

```python
    # inside the Value class
    def backwards(self):
        order = []
        visit(self,order)
        self.grad = 1
        for p in reversed(order):
            p.backwards_grad()
```

- **Recursion:** `visit` calls itself on each parent. It stops at a **leaf** (inputs and weights), whose `parents` is `()`, so the loop runs zero times.
- **Add after the parents:** every box lands after everything it was built from (a **topological sort**). For L = (w·x + b)·c: `[w, x, a, b, s, c, L]`.
- **Run it reversed:** L first, so every box has its own grad before it hands grads down. Adding *before* the loop brings back the all-zeros bug.
- **Tests (4 passing):** build order, hand-rule grads (w 4, x 6, b 2, c 7), a **gradient check** against the nudge method, and a lone-leaf edge case.

Bugs fixed on the way: `order = ()` wiping the caller's list, `box.parents[x]` (the loop already gives the parent), a 5-space indent, appending `p` instead of `box`, a recursive call missing `order`, and the missing line that fills `order`.

---

## Program changes

- **Rust moved to my AI-native OS project.** No Rust cards here; each session closes with "Did you do Rust today?"
- **AWS practice is on my own time.**
- **Block 4 is now math fluency (15 min) + Python & ML reps.**

**Rust:** planned for tonight; I'll report it at the start of the next session.

---

## Next

Math fluency starts with a graph's height vs. tilt. Then autograd part 4: a box used twice (like `a + a`) gets visited twice, so its grads double. Fix: remember which boxes were already visited.
