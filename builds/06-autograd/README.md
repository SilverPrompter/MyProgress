# 06 — Autograd: a scalar autograd engine (in progress)

Step 6 of the backprop path. Instead of writing every local slope by hand (as in `05-chain`), each number remembers **how it was made**, so the slopes can later be computed automatically.

```
w (3.0) ──┐
          ├─ * ──→ 6.0 ──┐
x (2.0) ──┘              ├─ + ──→ z (7.0)
               b (1.0) ──┘
```

## Part 1 (Day 31): the `Value` class records the graph

| Piece | What it holds |
|---|---|
| `data` | the number itself |
| `parents` | the two `Value` boxes it was made from (empty for inputs) |
| `op` | the operation that made it (`'*'`, `'+'`, or `''` for inputs) |
| `grad` | its slope, filled in later by `backward()` (starts at 0) |

`__mul__` and `__add__` are Python's operator hooks: writing `w * x` calls `w.__mul__(x)`. Each one returns a **new** `Value` that points back at both parents.

**Output:** `7.0` and `+` (z = 3 × 2 + 1, made by a `+`).

Written by me on Day 31, line by line with my own questions. Bugs I fixed along the way, several by reading the Python error myself: `_init_` → `__init__`, a missing `self`, a reversed assignment, `grad` stored as a local instead of on `self`, plain floats in the caller (so the class never ran), missing default arguments ("missing 2 required positional arguments"), returning floats instead of `Value`s ("unsupported operand type(s) for +: 'float' and 'Value'"), and parents stored as numbers instead of the boxes `(self, other)`.

## Part 2 (Days 32–33): the grad rules, by hand and then in code

**By hand (Day 32):** every box's grad = how far z moves when you nudge that box ÷ the nudge.

| Box | Its job | Grad | Rule |
|---|---|---|---|
| z | the answer | **1** | always 1: the starting point |
| b | added | **1** | `+` passes the grad straight through |
| w | multiplied by x | **2** | `*` → the other side's value (x) |
| x | multiplied by w | **3** | `*` → the other side's value (w) |

**In code (Day 33):** `backwards_grad()` makes a box hand its grad to its parents. Grads flow the opposite way to values: values go parents → child, grads go child → parents.

| Op | What each parent gets (added with `+=`, because paths add) |
|---|---|
| `+` | this box's grad, unchanged |
| `*` | the **other** parent's value × this box's grad (the chain rule: multiply along the path) |

Running it: set `z.grad = 1`, call `backwards_grad()` on z, then on the middle `w × x` box.

**Output:** `w.grad = 2.0`, `x.grad = 3.0`, `b.grad = 1` — matching the hand table.

**What I learned from a mistake:** when I accidentally left out z's call, every grad came out **0**. The middle box hadn't received its grad yet, so it handed down 0 × 3 and 0 × 2. **A box can only pass its grad back after it has received its own.**

Bugs fixed on the way: `=` vs `==` in the `if`, a missing `:` on `elif`, `"x"` instead of `"*"` for the op, `*=` instead of `+=`, updating `.data` instead of `.grad`, using a parent's `.grad` instead of its `.data`, and a missing `.data` (which would have tried `Value * 1`).

## Part 3 (Day 35): one call fills every grad

**The problem:** in part 2 I called `backwards_grad()` box by box, choosing the order by looking at the graph. The code can't see the graph. It only has each box's `parents`.

**`visit(box, order)`** walks the graph by recursion (a function that calls itself on a smaller piece):
- for each parent: `visit(parent, order)`, the same job one level down
- then add the box itself to `order`
- the base case is a **leaf**: `parents` is `()`, so the loop runs zero times and the leaf is just added

Adding the box **after** its parents means every box lands after everything it was built from. That list is a **topological sort**. For `L = (w*x + b) * c` it's `[w, x, a, b, s, c, L]`.

**`backwards()`** = make an empty `order`, `visit(self, order)`, set `self.grad = 1`, then call `backwards_grad()` on every box in `reversed(order)`. Reversed, every box runs **before** its parents, so it always has its own grad before it hands grads down. That fixes the all-zeros bug by design.

| Box | Grad from `L.backwards()` |
|---|---|
| s, c | 2, 7 |
| a, b | 2, 2 |
| w, x | 4, 6 |

**Tests (`test_autograd.py`, 4 passing):** build order, the hand-rule grads, a **gradient check** against the nudge method (all leaves agree to 4 decimals), and an edge case (a lone leaf gets grad 1).

Bugs fixed on the way: `order = ()` inside the function (wiped the caller's list, and tuples can't `.append`), `box.parents[x]` (the loop already hands you the parent, not a position), a 5-space indent, appending `p` (the leftover last parent) instead of `box`, a recursive call missing `order`, and forgetting the line that fills `order`, so the loop ran zero times.

## Part 4 (Day 36): a box used twice

**The bug:** with `a = w * x` and `y = a + a` (w = 3, x = 2), nudging by hand gives w.grad = **4**, but my engine said **8**. No error, just a wrong number.

**Why:** `y` has `a` as a parent twice, so `visit` added `a` to the list twice: `[w, x, a, w, x, a, y]`. `a` ran `backwards_grad()` twice and handed its full grad to w and x twice.

**The fix:** `visit` only does its work `if box not in order`. Now the list is `[w, x, a, y]`, and every box runs exactly once.

| Box | Before | After | By hand |
|---|---|---|---|
| a | 2 | 2 | 2 |
| w | 8 | **4** | 4 |
| x | 12 | **6** | 6 |

**Tests:** 6 passing, including this case and `a * a`.

## Part 5 (Day 38): training a neuron

`train.py` trains one neuron with the engine: x = 2, target = 10, starting at w = 3, b = 1.

| Step | Code |
|---|---|
| Zero the gradients | `w.grad = 0`, `b.grad = 0` |
| Predict | `pred = w * x + b` |
| Loss (squared error) | `err = pred + Value(-10)`, `loss = err * err` |
| Backward | `loss.backwards()` |
| Update | `w.data = w.data - lr * w.grad`, same for `b` |

I worked out the first step by hand before coding it: loss 9, ∂L/∂w = −12, ∂L/∂b = −6. The engine gave the same numbers.

**The bug:** the loss fell to 0.18, climbed back to 9, and kept swinging. The engine adds to `.grad` with `+=`, so each pass piled onto the last one. Resetting the gradients at the top of the loop fixed it (PyTorch's `optimizer.zero_grad()`).

**Learning rate:**

| lr | Loss | Result |
|---|---|---|
| 0.01 | 9 → 7.29 → 5.90 … 0.16 after 20 steps | converges slowly |
| 0.1 | 9 → 0 | lands in one step (a lucky fit for x = 2) |
| 0.3 | 9 → 36 → 144 … | diverges |

**Tests (`test_train.py`):** gradients match the hand calculation, a gradient check, zero error gives zero gradient, and the loss falls on every step.

## Part 6 (Day 39): subtraction and power

| Operation | How it's built | Gradient |
|---|---|---|
| `a - b` | From operations that already exist: `self + other * Value(-1)` | No new rule needed: 1 for a, −1 for b |
| `a ** n` | A new node that remembers n | The power rule: n · aⁿ⁻¹ × the node's gradient |

**The rule I learned:** combine **nodes** when the operations already exist, so the graph records everything. Use **`.data`** only when creating a new operation. My first `__sub__` used `.data` and an op of `'-'` with no gradient rule. The value was right, but every gradient was 0.

**Refactor check:** `train.py` now uses `err = pred - Value(10)` and `loss = err ** 2`. The output is identical to the old version.

**Tests (`test_sub_pow.py`):** hand-calculated values, a node minus itself, a gradient check with the power in the middle of a chain, and `a ** 2` against `a * a`.

## Part 7 (Day 41): the "change one thing" lab

I changed one thing at a time in `train.py`, predicted the result, then ran it. The baseline goes from a loss of 9 to 0.164 in 20 steps.

| Change | Loss after 20 steps | Why |
|---|---|---|
| Delete `loss.backwards()` | 9 (never moves) | The gradients stay 0, so the updates subtract 0 |
| Delete the update line for w | 4.18 | b can still learn, but w had the bigger gradient |
| Set the input x to 0 | 81 → 37.6 | w's gradient is x times the rest, so it's 0. Only b learns |
| Start w at 6 instead of 3 | 0.164 | The prediction starts too high, so the gradient is positive and w goes down |

**What I learned:** a parameter changes only if it has an update line and a gradient that isn't 0.

## Part 8 (Day 42): training on more than one example

With one example, the loss reaches 0 and the neuron still doesn't know the pattern. At x = 2 it only needs 2w + b = 10, and many pairs of w and b do that. `train_many.py` uses the same w and b for three examples (1 → 8, 2 → 10, 3 → 12) and lowers one combined loss.

| Trained on | w | b | Prediction for x = 10 (real answer 26) |
|---|---|---|---|
| 1 example | 4.2 | 1.6 | 43.6 |
| 3 examples | 2.001 | 5.997 | 26.0 |

**Sum or average?** With a learning rate of 0.1:

| Combined loss | Step 0 | Step 1 | Step 2 | Step 3 |
|---|---|---|---|---|
| Sum | 29 | 116 | 596 | 3,198 |
| Average | 9.67 | 2.92 | 2.70 | 2.58 |

Each example adds its own contribution to `w.grad`, so the sum's gradient grows with the amount of data and w overshoots. Dividing by the number of examples keeps the gradient about the same size. Squared errors, averaged, are the **mean squared error**.

**Tests (`test_train_many.py`):** the hand-calculated values (29, −32), a gradient check, the same data repeated 10 times gives the same gradient, and the trained neuron predicts an input it never saw.

## Next (part 9)

A neuron with more than one input.
