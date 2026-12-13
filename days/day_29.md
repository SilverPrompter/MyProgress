# Day 29

*December 13, 2026 · Light day after missing Friday and Saturday · Cards only · New Saturday plan: a weekly cumulative test*

---

## Review: 15 cards

**1 right, 5 shaky, 9 wrong.** Under the low headline, things are moving:

| Card | Thursday | Today |
|---|---|---|
| Layer by hand | 0 of 3 neurons | **2 of 3** (inputs used this time; neuron C was an arithmetic slip) |
| Shapes | W wrong | **W = (3, 4), right**, with its meaning |
| Logs | reason flipped | 3 parts clean, reason vague |
| Chain rule | add-across-paths blank | **every movement right** |
| Shadowing vs. `mut` | flipped | **concept right** |
| Two `&mut` | wrong | **right, graduated** |

**Root cause found (my wording):** the update-rule card listed "Loss: (w − 3)²" in its setup, so the loss looked like part of the update line. The card no longer does that. **The update line uses the weight and the slope, never the loss.**

**Hooks I want to keep:**
- **The derivative is the "m" of the loss curve** where I'm standing: how much the loss changes when I nudge one weight. (Same m as in y = mx + b.)
- **Movement vs. slope = distance vs. speed:** a 0.1 nudge that moves L by 0.6 means a slope of 0.6 ÷ 0.1 = 6.
- **Nudging measures, backprop computes, gradient descent moves.**
- **Softmax move 2 divides by the total, not by how many there are.** (`math.exp` is fine for the values.)
- **In W, each neuron is a column and each input is a row.** x₁ multiplies its whole row; each column adds up its own products.
- **Transpose** rearranges the same numbers. A **projection** makes new ones, and can change how many there are.
- **A number index can go stale silently; a slice can't,** because `&` and `&mut` can't mix.
- `[0..2]` = bytes 0 and 1. **The end number means "stop before."**

Still sticking: x is a **row** (1, 3), not a column; `dot()` loops over **positions** and **multiplies** (next time I run it in a file before answering).

---

## New: Saturday Week Test

My idea: instead of a plain light day, **Saturday is a cumulative test** of everything from Monday–Friday, mixed together, plus 45 minutes of AWS. It replaces Saturday's regular cards, and misses become cards. First one: **Saturday, Dec 19.**

---

## Week of Dec 7–13

- **Step 5 (chain rule) done:** `builds/05-chain` gives exactly 8.0, and found a dead ReLU.
- **Loss vs. slope** re-taught (Day 27) and held (3/3 on Day 28).
- **Rust chapter 4 done** (ownership, borrowing, slices).
- **AI Talk #4:** 11 levels, from a dead neuron to designing zero-trust AI control.
- Missed Friday and Saturday. **Goal for next week: no two-day gaps;** on a short day, do 20 minutes of cards instead.

**Next:** Day 30: 15-minute chain-rule recap → step 6, the autograd engine → Rust 5.1 (structs). AWS practice today.
