# Day 30

*December 14, 2026 · AWS practice 67% that morning · Cards: several old root causes fixed · Three method changes (mine) · What-if discovery: the input does double duty in the slope · Stopped tired before step 6*

---

## Review: 13 cards

**1 right, 8 shaky, 4 wrong.** Wrong cards are fewer than any day this week, and several long-running errors finally broke:

| Card | Before | Today |
|---|---|---|
| Derivative definition | missed 5 times | **"how much the loss changes when you nudge one weight"** ✅ |
| Update rule | put the loss where w goes (3 sessions) | **used w** ✅ (one 4.5 vs. 4.6 slip) |
| Chain rule, slope from movement | missed twice | **slope = 0.6 ÷ 0.1 = 6** ✅ |
| Softmax | no clean run since Day 22 | **7.39 / 2.72 / 1 → 0.665 / 0.245 / 0.090** ✅ |
| Shapes | x and output flipped | **(1, 3) @ (3, 4) → (1, 4)** ✅, graduated |
| Mean pooling | "don't know" | **[2, 2, 1]** ✅ |

I also started **writing my answers down** instead of doing everything in my head.

**Still open:**
- **Why subtract the slope:** the slope always points uphill, so subtracting walks downhill.
- **Backprop computes exactly; it doesn't guess.** (8.0 vs. 7.999)
- **`dot()`:** fixed positions and the return; the update line was backwards (the total that grows goes on the **left** of `+=`).
- **Slices and `&str`:** taught only once, late, so they get a proper re-teach instead of more cards.

---

## How I want to be taught (three changes I asked for)

1. **Open questions, not fill-in-the-blank.** Real interview questions won't be fill-in. Fill-in is only a fallback if I keep missing a card while writing my answers down.
2. **One clarifying question before grading** an unclear answer. On the slice card it turned "3 of 4 wrong" into: I know `[0..3]` is positions 0, 1, 2; I just slipped turning "first 2 bytes" into `[0..2]`. And my `[2..]` was right under the "third byte" reading.
3. **Intuition first, through what-if conversations about real code.** Change one thing, predict, discuss why, run it. Formulas come after.

---

## What-if: double the input

My neuron: w → z = w × input + bias → a = ReLU(z) → L = (a − target)², at w = 1.5.

**Change input 2 → 4.** I predicted the slope gets bigger ✅. By hand I got 25, which was the **loss** (I squared at the last link instead of using its slope). The program said **40**.

```
           FORWARD (values, the altitudes)
w ──→ z = w × input + bias ──→ a = ReLU(z) ──→ L = (a − target)²

           BACKWARD (local slopes, the tilts)
   dz/dw = input          da/dz = 1 or 0          dL/da = 2(a − target)

           slope = dz/dw × da/dz × dL/da
```

| Link | input = 2 | input = 4 | change |
|---|---|---|---|
| input (direct) | 2 | 4 | ×2 |
| 2(a − target), a went 3 → 6 in the forward pass | 4 | 10 | ×2.5 |
| **slope** | **8** | **40** | **×5** |

**The input does double duty:** it's how strongly w reaches z, **and** it pushes the output further from the target. The two effects multiply. That's why real training **normalizes inputs**: one huge feature would get huge slopes and take giant steps.

**Why keep local slopes separate:** each operation (multiply, add, ReLU, square) carries one small slope rule, and backprop just chains them. That's what **autograd** is, which is step 6.

---

**Next:** cards (C119 part 3 first, plus C102 and C99) → **step 6: the autograd engine** → Rust: re-teach slices with a memory picture.
