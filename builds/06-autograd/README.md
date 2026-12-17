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

## Next (part 3)

Visit the boxes in the right order **automatically** (a topological sort), so one `z.backward()` call fills in every grad. Then use it to train a neuron instead of nudging.
