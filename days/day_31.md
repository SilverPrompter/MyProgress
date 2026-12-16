# Day 31

*December 15, 2026 · Café, caffeinated, my best setup · Cards 43% (from 7% on Saturday) · `dot()` finally graduated · Step 6 started: my own `Value` class · Slices re-taught*

---

## Review: 14 cards

**6 right, 5 shaky, 2 wrong, 1 merged.** Right: softmax, gradient, logs, cross-entropy, **`dot()` (after 10+ tries, run in a file)**, and the `@` error.

**My changes to how cards work (all saved to the program):**
- **Fresh numbers every review.** It caught me writing an old card's number from memory.
- **Shuffled order.** Mean pooling and linear projection always came back to back, so I mixed them up.
- **Plain English first,** math term in parentheses. "Slope of L with respect to w" = "how much comes out the far end per unit put in."
- **Grids for every vector and matrix.** I freeze up without them.
- **Full-context code:** show who uses the result and a numbered timeline.
- **A repair round after every miss,** plus **built-in breaks** (halfway through cards and before the ML step).
- **Merged a duplicate card:** a single neuron is just one column of the layer card.

**Things that clicked:**
- **The chain rule as amplifiers:** traffic through amplifiers in series **multiplies** (×5 then ×4 = ×20); two routes hitting the same target **add** (20 + 6 = 26). Never average.
- **`dz/dx` isn't z ÷ x.** The d means "change in": (change in z) ÷ (change in x).
- **In `@`, the shared inner number gets summed away:** (1, 4) @ (4, 6) → (1, 6). Each output is one column's dot product. And 4 → 6 means it **expanded** the vector.
- **Returning `&s` vs. `s`:** a function frees whatever it **still** owns when it ends. Returning `s` hands ownership (the car title) to the caller first; returning `&s` hands out a key to something that's about to be freed.

---

## Step 6: autograd, part 1

**Autograd = automatic gradient.** My hand-written `chain_slope` only worked for one formula. Autograd makes every number **remember how it was made**, so the slopes can be worked out for any formula.

**New Python: magic methods.** Python rewrites `a * b` as `a.__mul__(b)` and `a + b` as `a.__add__(b)`. No `if` needed; it's like a web router sending `/login` to its handler. If a type has no handler, you get `TypeError: unsupported operand type(s)`, which is Python's 404 (and it's what my old `@` error on lists really meant).

**class → object → method:** the class is the blueprint, `Value(3.0)` builds one object, and methods (`__mul__`) work on that object through `self`.

**My `Value`:**
- `__init__(self, data, parents=(), op='')` stores data, parents, op, and grad (starting at 0).
- `__mul__` and `__add__` do the math **and return a new `Value`** with the parents `(self, other)` and the op.
- `w * x + b` with 3, 2, 1 → **7.0, `+`** ✅

**Why parents must be the boxes, not `.data`:** the backward pass walks from z back to w. Each box points to the boxes that made it. A bare number has no parents, so the trail would stop there.

```
z (7.0, '+')
├── [0] box 6.0 ('*') ──→ w (3), x (2)     inputs: parents=(), op=''
└── [1] b (1)
```

**The two slope rules autograd needs** (worked out in the what-ifs):

| Box | Passes a nudge back by... | For z = w·x + b |
|---|---|---|
| `*` | multiplying by **the other input's data** | slope for w = x = 2, slope for x = w = 3 |
| `+` | passing it **straight through** (×1) | slope for b = 1 |

---

## Rust: slices, re-taught

- A `String` **owns** its text on the heap (ptr, len, **cap** = reserved room to grow). A literal `"hello"` is **baked into the program**, and its type is `&str`.
- A **slice** is a window (pointer + length) onto **any** text: part of a String or a literal.
- `[start..end]` = start here, stop **before** end. In "pentest": "pen" = `[0..3]`, "test" = `[3..7]`, the whole word = `[..]`.
- `&str` is the better parameter because it accepts **both** Strings and literals.
- **A slice is a borrow,** so clearing the String while the slice is in use is a compile error. A plain index number isn't tied to anything, so it goes stale silently.

---

## How I learn best (confirmed today)

**Short, one idea at a time, with a check after each piece.** Long multi-idea replies stalled the build for 6 exchanges; once replies got short, it clicked in two.

**Next:** cards (shuffled, fresh numbers) → **autograd part 2: `backward()`** → Rust 5.1 (structs).
