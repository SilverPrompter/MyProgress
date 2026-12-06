# Day 24

*December 5, 2026 · Saturday · Step 4 build finished, first solo `dot()`, Rust ownership part 2: borrowing · A day of fixing how I'm taught*

---

## Review: 14 cards, and a better system

**6 right of 14 (43%).** All four Rust cards were right, including the double-free one I couldn't recall on Thursday.

The bigger result was fixing **how the cards work**. I'd been asked the same idea through several overlapping cards and in pieces, so correct answers started to feel wrong and I'd second-guess them. New rules:
- **One concept per card.** 12 overlapping cards were merged into the ones they duplicated.
- **Asked once, graded once.** I answer, get a critical grade with what was missing, and move on.
- **The question says what a complete answer needs.** No hidden requirements.
- **Examples show every part:** the inputs right next to the weights, bias, and output.

That last one fixed a confusion I'd had for a week. In the W tables the input x was never shown, so the weights looked like inputs. With everything labeled:

```
INPUTS        WEIGHTS (W)                     BIAS        OUTPUT
x = [2, 3]    neuron A: [0.5, −1] (column A)  b_A = 0.5   ReLU(2×0.5 + 3×(−1) + 0.5) = 0
              neuron B: [2, −0.5] (column B)  b_B = 0     ReLU(2×2 + 3×(−0.5) + 0)   = 2.5
              neuron C: [1, 1]    (column C)  b_C = −1    ReLU(2×1 + 3×1 − 1)        = 4
```

- **Every neuron sees the whole input**, each with its own weights.
- **Rows** = one input's weights going out to every neuron. **Columns** = one neuron's weights, one per input.

Also re-learned: **ln gives you the power.** ln(x) asks "e to what power = x?" Below 1 → negative, exactly 1 → 0, above 1 → positive. That's why cross-entropy is **−ln(p)**: p is between 0 and 1, so the minus makes the loss positive.

---

## Python build: [`builds/04-slope/`](../builds/04-slope)

- **`slope(f, w)`** measures a slope just by nudging: (f(w + h) − f(w − h)) / 2h. It gives −6.000000000013 at w = 0 with no formula. **h measures, and the learning rate moves:** two small numbers, different jobs.
- **`descend(f, w, lr, steps)`**: gradient descent. 0 → 0.6 → 1.08 → … → 2.68 in 10 steps, **3** in 100 steps, and it **diverges** at learning rate 1.05.

Bugs: multiplying by the function's **name** instead of **calling** it (a bare name is the recipe, not the number, and parameters never fill themselves in from matching names), and computing the new `w` without ever storing it (the output was 0 ten times).

From now on, builds are described **in words, not syntax**, so I work out the Python myself.

## Solo rep: `dot(a, b)` from a blank file

Length check, `ValueError`, `range(len(a))`, `a[i] * b[i]`, all correct with no help. That card had missed five sessions in a row.

---

## Rust: chapter 4.2, references and borrowing (1 pomodoro)

- **`&` = a reference: borrowing without taking ownership.** The owner never changes, so the original stays valid.
- **Only one `&mut` at a time** (or any number of read-only `&`, never both). Two `&mut` at once is a compile error. It prevents **data races**.
- **No dangling references.** Returning `&s` from a function where `s` gets dropped would point to freed memory (**use-after-free**). Fix: return the `String` itself.

Every Rust rule so far blocks a memory bug I know from security work: double free, data race, use-after-free.

---

## Numbers

- Cards: 14 (6 ✅ 8 🟡/❌); 12 merged; 3 new (borrowing)
- Builds: 4 (`01-neuron`, `02-layer`, `03-loss`, `04-slope`) + first solo rep
- Backprop path: steps 1–4 done, 2 to go (chain rule, then autograd)
- Rust: ch. 1–4.2 (4.2 took 1 pomodoro)

## Next: Monday (Day 25)

- **Step 5: backprop is the chain rule**
- Rust 4.3 (slices)
- Sunday is rest. AWS practice questions before Monday if there's time.
