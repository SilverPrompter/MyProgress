# Day 23

*December 4, 2026 · Step 4 of the backprop path: training follows the slope · Build paused, finishing next session*

---

## Review: 15 cards

**7 right, 8 missed or shaky (47%)**, up from 20% yesterday. Six of yesterday's misses came back right:
- **Two meanings of "layer":** the neural network layer (`ReLU(x @ W + b)`) is a component of the transformer layer.
- **Ownership:** a moved String is a **compile error**, first try, every time today. The rule that works: *if I can spot the problem by reading the code, so can the compiler.*
- **Cross-entropy:** confident in the right answer → small loss; confident in the wrong one → big loss.
- `if len(a) != len(b): raise ValueError(...)`, perfect first try.

**Root cause #3, underneath the row/column mix-up:** in math a single vector is drawn standing up, as a column, and I'd heard "each neuron's weights are a column of W." So every inner list felt like a column. In Python, **each inner list is a row** (one per input), and each neuron's weights run **down** a column, collected across the rows. That's why `column()` exists.

**Still needs reps:** the plain dot product. The neuron (W, bias, ReLU) keeps taking over. The fix is a solo rep: write `dot(a, b)` from a blank file.

---

## ML step: training follows the slope

Training = change each weight so the loss goes down. The **slope** (derivative) says how:

- **Slope = how much the loss changes when you nudge a weight a tiny bit.**
- **Sign** = direction. Negative means increasing the weight lowers the loss.
- **Size** = how sensitive the loss is to that weight.

Gradient descent on a toy valley, loss(w) = (w − 3)², slope = 2(w − 3), learning rate 0.1:

```
new_w = w − learning_rate × slope
```

| Start | Slope | Step | Direction |
|---|---|---|---|
| w = 0 | −6 | 0 − 0.1 × (−6) = **0.6** | right, toward 3 |
| w = 5 | +4 | 5 − 0.1 × 4 = **4.6** | left, toward 3 |

**Why it subtracts:** the slope points **uphill**, so subtracting walks **downhill** from either side. Adding would go the wrong way (0 → −0.6). Steps shrink near the bottom because the slope shrinks. Slope ≈ 0 is convergence. A learning rate that's too big overshoots back and forth and flies out of the valley. I watched it happen in an interactive version with the equation updating live.

**The gradient** = all the slopes of a real network's millions of weights. Nudging each weight separately is far too slow, so **backprop** (step 5) computes them all in one backward pass.

---

## Python build: `builds/04-slope/` (in progress)

Goal: `slope(f, w)` measures the slope by nudging (`(f(w + h) − f(w − h)) / (distance between the two points)`), and `descend(f, w, lr, steps)` walks downhill. Paused right at the formula; finishing next session.

## Rust

Skipped (late night). Ch. 4.2 next, timed.

---

## Numbers

- Cards: 15 (7 ✅ 8 🟡/❌), 3 new (derivative, update rule, gradient)
- Backprop path: steps 1–3 done, step 4 concept done, its build in progress
- Comprehension tracker: started yesterday (first recall, build independence, prompts to understanding)

## Next

- Cards (learning cards first)
- Finish `builds/04-slope`, then write `dot(a, b)` from a blank file, solo
- Rust ch. 4.2 (references and borrowing), timed
- AWS: practice questions this weekend, and book the exam
