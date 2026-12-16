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

## Next (part 2)

`backward()`: start with z.grad = 1, then walk back through the parents using the local rules: `*` passes each parent the **other** parent's data; `+` passes the slope straight through. Check against `05-chain`'s nudged slopes.
